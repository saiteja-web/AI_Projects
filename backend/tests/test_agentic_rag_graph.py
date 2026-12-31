"""Unit tests for the LangGraph foundation; no Gemini or PostgreSQL calls."""

import json

import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.agents import nodes
from app.agents.graph import create_graph
from app.agents.state import initialize_state


def _initial_state(max_attempts=3):
    return initialize_state(
        session_id="session-1",
        request_id="request-1",
        original_query="What is covered?",
        model_id="gemini-3.6-flash",
        chat_history=[{"role": "user", "content": "Tell me about the policy."}],
        max_attempts=max_attempts,
    )


def test_initialize_state_sets_all_fields_and_is_json_serializable():
    state = _initial_state()

    assert state["session_id"] == "session-1"
    assert state["request_id"] == "request-1"
    assert state["attempt_count"] == 0
    assert state["max_attempts"] == 3
    assert state["execution_status"] == "pending"
    assert state["retrieved_chunks"] == []
    assert state["relevant_chunks"] == []
    assert state["evidence_status"] == "not_evaluated"
    assert state["grading_status"] == "pending"
    json.dumps(state)


def test_query_understanding_provider_exception_is_traced_without_history_text(monkeypatch, caplog):
    private_history = "private conversation detail"

    class FailingLLM:
        def structured_predict(self, *_args, **_kwargs):
            raise RuntimeError(f"provider failed for {private_history}")

    monkeypatch.setattr(nodes, "create_llm", lambda *_args, **_kwargs: FailingLLM())
    state = _initial_state()
    state["chat_history"] = [{"role": "user", "content": private_history}]
    graph = create_graph(checkpointer=MemorySaver())

    with caplog.at_level("ERROR", logger="app.agents.graph"):
        with pytest.raises(RuntimeError):
            graph.invoke(state, {"configurable": {"thread_id": "understanding-error"}})

    assert "stage=understand_query" in caplog.text
    assert "exception_class=RuntimeError" in caplog.text
    assert "Traceback (most recent call last)" in caplog.text
    assert private_history not in caplog.text
    assert "RuntimeError: provider failed for [REDACTED]" in caplog.text


@pytest.mark.parametrize(
    "overrides, expected_status",
    [
        (True, "sufficient_evidence"),
        (False, "insufficient_evidence"),
    ],
)
def test_graph_updates_state_and_routes_from_grading(overrides, expected_status):
    observed = {}

    def understand(state):
        return {
            "standalone_query": state["original_query"],
            "retrieval_query": state["original_query"],
            "execution_status": "running",
        }

    def retrieve(state):
        observed["query_for_retrieval"] = state["standalone_query"]
        return {
            "attempt_count": state["attempt_count"] + 1,
            "retrieval_status": "succeeded",
            "retrieval_attempt_history": [
                {
                    "attempt": state["attempt_count"] + 1,
                    "query": state["retrieval_query"] or state["standalone_query"],
                    "rewriting_reason": "",
                    "retrieval_status": "succeeded",
                    "relevance_assessment": "not_evaluated",
                    "missing_information": [],
                }
            ],
            "retrieved_chunks": [
                {
                    "chunk_id": "c1",
                    "text": "Evidence text",
                    "metadata": {"page": 2, "section": "Policy"},
                    "score": 0.7,
                }
            ],
        }

    def grade(state):
        observed["chunks_for_grading"] = state["retrieved_chunks"]
        return {
            "relevance_results": [
                {
                    "chunk_id": "c1",
                    "classification": "relevant",
                    "rationale": "Direct support",
                    "supported_facts": ["Evidence text"],
                    "missing_information": [],
                }
            ],
            "relevant_chunks": state["retrieved_chunks"],
            "evidence_status": "sufficient" if overrides else "insufficient",
            "evidence_sufficient": overrides,
        }

    graph = create_graph(
        node_overrides={
            "understand_query": understand,
            "retrieve_documents": retrieve,
            "grade_evidence": grade,
            "generate_answer": lambda state: {
                "answer_generation_status": "succeeded",
                "citation_validation_status": "valid",
            },
            "verify_grounding": lambda state: {
                "grounding_status": "valid",
                "grounding_verdict": "verified",
                "grounding_retryable": False,
            },
        }
    )

    result = graph.invoke(_initial_state(max_attempts=3 if overrides else 1))

    assert observed["query_for_retrieval"] == "What is covered?"
    assert observed["chunks_for_grading"][0]["chunk_id"] == "c1"
    assert result["attempt_count"] == 1
    assert result["relevance_results"][0]["classification"] == "relevant"
    assert result["execution_status"] == (
        "completed" if overrides else expected_status
    )


@pytest.mark.parametrize(
    "evidence_status, expected_execution_status",
    [
        ("conflicting", "conflicting_evidence"),
        ("grading_failed", "grading_failed"),
    ],
)
def test_graph_routes_conflict_and_grading_failure_separately(
    evidence_status, expected_execution_status
):
    graph = create_graph(
        checkpointer=MemorySaver() if evidence_status == "conflicting" else None,
        node_overrides={
            "understand_query": lambda state: {
                "standalone_query": state["original_query"],
                "retrieval_query": state["original_query"],
            },
            "retrieve_documents": lambda state: {
                "attempt_count": state["attempt_count"] + 1,
                "retrieval_status": "succeeded",
                "retrieval_attempt_history": [
                    {
                        "attempt": state["attempt_count"] + 1,
                        "query": state["original_query"],
                        "rewriting_reason": "",
                        "retrieval_status": "succeeded",
                        "relevance_assessment": "not_evaluated",
                        "missing_information": [],
                    }
                ],
                "retrieved_chunks": [],
            },
            "grade_evidence": lambda state: {
                "evidence_status": evidence_status,
                "evidence_sufficient": False,
            },
            "generate_conflict_draft": lambda state: {
                "answer_generation_status": "succeeded",
                "citation_validation_status": "valid",
                "answer": "Conflict draft",
            },
        }
    )

    result = graph.invoke(
        _initial_state(max_attempts=1),
        {"configurable": {"thread_id": f"status-{evidence_status}"}}
        if evidence_status == "conflicting"
        else None,
    )

    if evidence_status == "conflicting":
        assert result["execution_status"] == "awaiting_review"
        assert result["__interrupt__"]
    else:
        assert result["execution_status"] == expected_execution_status


def test_graph_rejects_invalid_initial_state():
    graph = create_graph()
    invalid_state = {"session_id": "session-1"}

    with pytest.raises(ValueError, match="request_id"):
        graph.invoke(invalid_state)


def test_graph_rejects_unknown_node_override():
    with pytest.raises(ValueError, match="Unknown graph node"):
        create_graph(node_overrides={"answer": lambda state: {}})


def test_retrieve_node_serializes_existing_rag_nodes(monkeypatch):
    class FakeNode:
        node_id = "chunk-1"
        metadata = {"page": 3, "section": "Benefits", "extra": ("a", "b")}

        def get_content(self):
            return "The document evidence."

    monkeypatch.setattr(
        nodes.rag_service, "retrieve_documents", lambda *args: [FakeNode()]
    )
    state = _initial_state()
    state["standalone_query"] = "What benefits?"

    update = nodes.retrieve_documents(state)

    assert update["attempt_count"] == 1
    assert update["retrieved_chunks"] == [
        {
            "chunk_id": "chunk-1",
            "text": "The document evidence.",
            "metadata": {"page": 3, "section": "Benefits", "extra": ["a", "b"]},
            "score": None,
        }
    ]
    json.dumps(update)


def test_grade_node_uses_structured_mock_and_separates_relevant_chunks(monkeypatch):
    class FakeLLM:
        def structured_predict(self, output_type, prompt, **kwargs):
            assert kwargs["query"] == "What benefits?"
            return output_type.model_validate(
                {
                    "overall_assessment": "sufficient",
                    "chunk_grades": [
                        {
                            "chunk_id": "c1",
                            "classification": "relevant",
                            "rationale": "Directly answers the question.",
                            "supported_facts": ["benefit details"],
                            "missing_information": [],
                        },
                        {
                            "chunk_id": "c2",
                            "classification": "irrelevant",
                            "rationale": "Different topic.",
                            "supported_facts": [],
                            "missing_information": ["benefit details"],
                        },
                    ],
                    "relevant_chunk_ids": ["c1"],
                    "partially_relevant_chunk_ids": [],
                    "irrelevant_chunk_ids": ["c2"],
                    "missing_information": [],
                    "conflict_description": None,
                }
            )

    monkeypatch.setattr(nodes, "create_llm", lambda *args, **kwargs: FakeLLM())
    state = _initial_state()
    state["standalone_query"] = "What benefits?"
    state["retrieved_chunks"] = [
        {"chunk_id": "c1", "text": "benefits", "metadata": {}, "score": 0.2},
        {"chunk_id": "c2", "text": "other", "metadata": {}, "score": 0.9},
    ]

    update = nodes.grade_evidence(state)

    assert update["evidence_sufficient"] is True
    assert update["evidence_status"] == "sufficient"
    assert [item["chunk_id"] for item in update["relevant_chunks"]] == ["c1"]
    assert len(update["relevance_results"]) == 2

