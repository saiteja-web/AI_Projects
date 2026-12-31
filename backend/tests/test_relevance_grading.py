"""Structured relevance grading and application routing policy tests."""

import pytest
from pydantic import ValidationError

from app.agents import nodes
from app.agents.state import initialize_state


def _state(chunks=None, attempt_count=1):
    state = initialize_state(
        session_id="session-1",
        request_id="request-1",
        original_query="What is the annual leave entitlement and carry-forward limit?",
        model_id="gemini-3.6-flash",
    )
    state["standalone_query"] = state["original_query"]
    state["attempt_count"] = attempt_count
    state["retrieved_chunks"] = chunks if chunks is not None else [
        _chunk("c1", "Employees receive 24 annual leave days."),
        _chunk("c2", "Unused leave can be carried forward up to 10 days."),
    ]
    return state


def _chunk(chunk_id, text, metadata=None):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": metadata or {"page": 1, "section": "Leave"},
        "score": 0.5,
    }


def _grade(chunk_id, classification, facts=(), missing=(), rationale="graded"):
    return {
        "chunk_id": chunk_id,
        "classification": classification,
        "rationale": rationale,
        "supported_facts": list(facts),
        "missing_information": list(missing),
    }


def _response(grades, assessment, missing=(), conflict=None):
    ids = {
        kind: [item["chunk_id"] for item in grades if item["classification"] == kind]
        for kind in ("relevant", "partially_relevant", "irrelevant")
    }
    return {
        "overall_assessment": assessment,
        "chunk_grades": grades,
        "relevant_chunk_ids": ids["relevant"],
        "partially_relevant_chunk_ids": ids["partially_relevant"],
        "irrelevant_chunk_ids": ids["irrelevant"],
        "missing_information": list(missing),
        "conflict_description": conflict,
    }


@pytest.mark.parametrize(
    "response_model",
    [nodes.EvidenceGradeResult, nodes.GroundingEvaluation, nodes.QueryRewriteResult],
)
def test_gemini_response_schemas_omit_unsupported_keyword(response_model):
    schema = response_model.model_json_schema()

    def contains_additional_properties(value):
        if isinstance(value, dict):
            return "additionalProperties" in value or any(
                contains_additional_properties(child) for child in value.values()
            )
        if isinstance(value, list):
            return any(contains_additional_properties(child) for child in value)
        return False

    assert not contains_additional_properties(schema)


def test_evidence_response_validation_still_rejects_extra_fields():
    with pytest.raises(ValidationError):
        nodes.EvidenceGradeResult.model_validate(
            {
                "overall_assessment": "sufficient",
                "chunk_grades": [],
                "relevant_chunk_ids": [],
                "partially_relevant_chunk_ids": [],
                "irrelevant_chunk_ids": [],
                "unexpected": "not accepted",
            }
        )


class FakeLLM:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def structured_predict(self, output_type, prompt, **kwargs):
        self.calls.append((output_type, kwargs))
        if self.error:
            raise self.error
        return self.result


def _run(monkeypatch, state, raw_result=None, error=None):
    llm = FakeLLM(raw_result, error)
    monkeypatch.setattr(nodes, "create_llm", lambda *args, **kwargs: llm)
    return nodes.grade_evidence(state), llm


def test_all_relevant_chunks_are_sufficient(monkeypatch):
    chunks = [_chunk("c1", "24 days"), _chunk("c2", "10 days")]
    raw = _response(
        [
            _grade("c1", "relevant", facts=["24 annual leave days"]),
            _grade("c2", "relevant", facts=["Carry forward up to 10 days"]),
        ],
        "sufficient",
    )

    update, _ = _run(monkeypatch, _state(chunks), raw)

    assert update["evidence_status"] == "sufficient"
    assert update["evidence_sufficient"] is True
    assert update["relevant_chunk_ids"] == ["c1", "c2"]
    assert update["relevance_results"][0]["supported_facts"] == [
        "24 annual leave days"
    ]


def test_all_irrelevant_chunks_are_insufficient(monkeypatch):
    raw = _response(
        [
            _grade("c1", "irrelevant"),
            _grade("c2", "irrelevant"),
        ],
        "insufficient",
        missing=["annual entitlement", "carry-forward limit"],
    )

    update, _ = _run(monkeypatch, _state(), raw)

    assert update["evidence_status"] == "insufficient"
    assert update["evidence_sufficient"] is False
    assert update["irrelevant_chunk_ids"] == ["c1", "c2"]
    assert update["relevant_chunks"] == []


def test_partial_chunks_collectively_satisfy_multi_part_query(monkeypatch):
    raw = _response(
        [
            _grade("c1", "partially_relevant", facts=["24 annual leave days"]),
            _grade("c2", "partially_relevant", facts=["Carry forward up to 10 days"]),
        ],
        "sufficient",
    )

    update, _ = _run(monkeypatch, _state(), raw)

    assert update["evidence_status"] == "sufficient"
    assert update["evidence_sufficient"] is True
    assert update["partially_relevant_chunk_ids"] == ["c1", "c2"]
    assert [item["chunk_id"] for item in update["relevant_chunks"]] == ["c1", "c2"]


def test_partial_chunks_with_combined_gap_remain_insufficient(monkeypatch):
    raw = _response(
        [
            _grade("c1", "partially_relevant", facts=["24 days"]),
            _grade("c2", "partially_relevant", facts=["carry-forward exists"]),
        ],
        "insufficient",
        missing=["the carry-forward limit"],
    )

    update, _ = _run(monkeypatch, _state(), raw)

    assert update["evidence_status"] == "insufficient"
    assert update["missing_information"] == ["the carry-forward limit"]
    assert len(update["relevant_chunks"]) == 2


def test_conflicting_evidence_is_a_distinct_routing_status(monkeypatch):
    raw = _response(
        [
            _grade("c1", "relevant", facts=["24 days"]),
            _grade("c2", "relevant", facts=["30 days"]),
        ],
        "conflicting",
        conflict="Two sections state different annual leave entitlements.",
    )

    update, _ = _run(monkeypatch, _state(), raw)

    assert update["evidence_assessment"] == "conflicting"
    assert update["evidence_status"] == "conflicting"
    assert update["conflict_description"]
    assert update["evidence_sufficient"] is False


def test_empty_retrieval_skips_model_and_is_not_a_grading_error(monkeypatch):
    state = _state(chunks=[])

    def unexpected_llm(*args, **kwargs):
        raise AssertionError("empty retrieval must not call Gemini")

    monkeypatch.setattr(nodes, "create_llm", unexpected_llm)
    update = nodes.grade_evidence(state)

    assert update["grading_status"] == "empty_retrieval"
    assert update["evidence_status"] == "insufficient"
    assert "attempt_count" not in update
    assert state["attempt_count"] == 1


def test_duplicate_chunk_ids_are_deduplicated_before_grading(monkeypatch):
    duplicate = _chunk("c1", "24 annual leave days")
    state = _state([duplicate, duplicate.copy()])
    raw = _response([_grade("c1", "relevant", facts=["24 days"])], "sufficient")

    update, llm = _run(monkeypatch, state, raw)

    assert update["evidence_status"] == "sufficient"
    assert len(llm.calls) == 1
    assert '"chunk_id": "c1"' in llm.calls[0][1]["chunks"]
    assert llm.calls[0][1]["chunks"].count('"chunk_id"') == 1


def test_same_duplicate_id_with_different_evidence_is_invalid_input(monkeypatch):
    state = _state([_chunk("c1", "24 days"), _chunk("c1", "30 days")])

    update, llm = _run(monkeypatch, state, {"unused": "result"})

    assert update["grading_status"] == "invalid_input"
    assert update["evidence_status"] == "grading_failed"
    assert not llm.calls


def test_malformed_pydantic_payload_is_not_treated_as_insufficient(monkeypatch):
    state = _state()
    raw = {"overall_assessment": "sufficient", "chunk_grades": []}

    update, _ = _run(monkeypatch, state, raw)

    assert update["grading_status"] == "invalid_output"
    assert update["evidence_status"] == "grading_failed"
    assert update["evidence_sufficient"] is False
    assert "attempt_count" not in update


def test_invalid_json_is_not_treated_as_insufficient(monkeypatch):
    update, _ = _run(monkeypatch, _state(), "{not-json")

    assert update["grading_status"] == "invalid_output"
    assert update["evidence_status"] == "grading_failed"
    assert update["evidence_sufficient"] is False


def test_unexpected_llm_response_type_is_invalid_output(monkeypatch):
    update, _ = _run(monkeypatch, _state(), object())

    assert update["grading_status"] == "invalid_output"
    assert update["evidence_status"] == "grading_failed"


def test_grading_exception_is_distinct_and_does_not_increment_attempts(monkeypatch):
    state = _state(attempt_count=2)

    update, _ = _run(monkeypatch, state, error=TimeoutError("Gemini timed out"))

    assert update["grading_status"] == "error"
    assert update["evidence_status"] == "grading_failed"
    assert update["grading_error"] == "TimeoutError"
    assert "attempt_count" not in update
    assert state["attempt_count"] == 2

