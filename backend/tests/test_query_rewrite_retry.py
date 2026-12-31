"""Bounded query rewrite and retrieval retry tests; all LLM/RAG work is mocked."""

from app.agents import nodes
from app.agents.graph import create_graph
from app.agents.state import initialize_state
from langgraph.checkpoint.memory import MemorySaver


def _state():
    return initialize_state(
        session_id="session-1",
        request_id="request-1",
        original_query="What is the leave policy?",
        model_id="gemini-3.6-flash",
    )


def _graph(assessments, rewrites=()):
    calls = {"queries": [], "rewrite_count": 0}

    def understand(state):
        return {
            "standalone_query": state["original_query"],
            "retrieval_query": state["original_query"],
            "execution_status": "running",
        }

    def retrieve(state):
        attempt = state["attempt_count"] + 1
        query = state["retrieval_query"]
        calls["queries"].append(query)
        history = list(state["retrieval_attempt_history"])
        history.append(
            {
                "attempt": attempt,
                "query": query,
                "rewriting_reason": state["rewriting_reason"],
                "retrieval_status": "succeeded",
                "relevance_assessment": "not_evaluated",
                "missing_information": [],
            }
        )
        return {
            "attempt_count": attempt,
            "retrieval_status": "succeeded",
            "retrieval_error": "",
            "retrieval_query": query,
            "retrieval_attempt_history": history,
            "retrieved_chunks": [],
        }

    def grade(state):
        assessment = assessments[state["attempt_count"] - 1]
        history = list(state["retrieval_attempt_history"])
        latest = dict(history[-1])
        latest["relevance_assessment"] = assessment
        latest["missing_information"] = (
            ["carry-forward limit"] if assessment == "insufficient" else []
        )
        history[-1] = latest
        return {
            "evidence_assessment": assessment,
            "evidence_status": assessment,
            "evidence_sufficient": assessment == "sufficient",
            "grading_status": "valid",
            "retrieval_attempt_history": history,
            "missing_information": latest["missing_information"],
            "relevance_results": [],
        }

    def rewrite(state):
        index = calls["rewrite_count"]
        calls["rewrite_count"] += 1
        return {
            "retrieval_query": rewrites[index],
            "rewriting_reason": "Missing carry-forward limit.",
            "rewrite_status": "valid",
            "rewrite_error": "",
        }

    graph = create_graph(
        node_overrides={
            "understand_query": understand,
            "retrieve_documents": retrieve,
            "grade_evidence": grade,
            "rewrite_query": rewrite,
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
    return graph, calls


def test_sufficient_evidence_on_first_attempt():
    graph, calls = _graph(["sufficient"])

    result = graph.invoke(_state())

    assert result["attempt_count"] == 1
    assert calls["queries"] == ["What is the leave policy?"]
    assert calls["rewrite_count"] == 0
    assert result["execution_status"] == "completed"
    assert result["termination_reason"] == "answer_grounded"


def test_first_insufficient_then_second_sufficient():
    graph, calls = _graph(
        ["insufficient", "sufficient"], ["annual leave carry-forward limit"]
    )

    result = graph.invoke(_state())

    assert result["attempt_count"] == 2
    assert calls["queries"] == [
        "What is the leave policy?",
        "annual leave carry-forward limit",
    ]
    assert calls["rewrite_count"] == 1
    assert result["retrieval_attempt_history"][1]["rewriting_reason"]
    assert result["execution_status"] == "completed"


def test_two_unsuccessful_attempts_then_third_sufficient():
    graph, calls = _graph(
        ["insufficient", "insufficient", "sufficient"],
        ["annual leave entitlement", "leave carry-forward cap"],
    )

    result = graph.invoke(_state())

    assert result["attempt_count"] == 3
    assert len(calls["queries"]) == 3
    assert calls["rewrite_count"] == 2
    assert [item["attempt"] for item in result["retrieval_attempt_history"]] == [1, 2, 3]
    assert [item["relevance_assessment"] for item in result["retrieval_attempt_history"]] == [
        "insufficient",
        "insufficient",
        "sufficient",
    ]
    assert result["execution_status"] == "completed"


def test_insufficient_after_three_attempts_has_no_fourth_retrieval():
    graph, calls = _graph(
        ["insufficient", "insufficient", "insufficient"],
        ["annual leave entitlement", "leave carry-forward cap"],
    )

    result = graph.invoke(_state())

    assert result["attempt_count"] == 3
    assert len(calls["queries"]) == 3
    assert calls["rewrite_count"] == 2
    assert result["execution_status"] == "insufficient_evidence"
    assert result["termination_reason"] == "max_retrieval_attempts_reached"


def test_conflict_terminates_without_rewriting():
    calls = {"rewrite_count": 0}
    graph = create_graph(
        checkpointer=MemorySaver(),
        node_overrides={
            "understand_query": lambda state: {
                "standalone_query": state["original_query"],
                "retrieval_query": state["original_query"],
            },
            "retrieve_documents": lambda state: {
                "attempt_count": 1,
                "retrieval_status": "succeeded",
                "retrieved_chunks": [],
            },
            "grade_evidence": lambda state: {
                "evidence_status": "conflicting",
                "conflict_description": "Two policies disagree.",
                "relevant_chunks": [{"chunk_id": "a", "text": "policy", "metadata": {}, "score": None}],
                "relevant_chunk_ids": ["a"],
            },
            "generate_conflict_draft": lambda state: {
                "answer_generation_status": "succeeded",
                "citation_validation_status": "valid",
                "answer": "Draft",
            },
            "rewrite_query": lambda state: calls.update(rewrite_count=calls["rewrite_count"] + 1) or {},
        },
    )

    result = graph.invoke(
        _state(), {"configurable": {"thread_id": "conflicting-request"}}
    )

    assert result["attempt_count"] == 1
    assert calls["rewrite_count"] == 0
    assert result["execution_status"] == "awaiting_review"
    assert result["__interrupt__"][0].value["reason"] == "Two policies disagree."


def test_grading_failure_terminates_without_retrieval_retry():
    graph, calls = _graph(["grading_failed"], rewrites=[])

    result = graph.invoke(_state())

    assert result["attempt_count"] == 1
    assert calls["rewrite_count"] == 0
    assert result["execution_status"] == "grading_failed"


def test_failed_rewrite_terminates_without_repeating_previous_query():
    calls = {"retrievals": 0, "rewrites": 0}

    def retrieve(state):
        calls["retrievals"] += 1
        attempt = state["attempt_count"] + 1
        history = list(state["retrieval_attempt_history"])
        history.append(
            {
                "attempt": attempt,
                "query": state["retrieval_query"],
                "rewriting_reason": state["rewriting_reason"],
                "retrieval_status": "succeeded",
                "relevance_assessment": "not_evaluated",
                "missing_information": [],
            }
        )
        return {
            "attempt_count": attempt,
            "retrieval_status": "succeeded",
            "retrieval_attempt_history": history,
            "retrieved_chunks": [],
        }

    def grade(state):
        history = list(state["retrieval_attempt_history"])
        latest = dict(history[-1])
        latest["relevance_assessment"] = "insufficient"
        history[-1] = latest
        return {
            "evidence_status": "insufficient",
            "evidence_assessment": "insufficient",
            "evidence_sufficient": False,
            "retrieval_attempt_history": history,
        }

    def rewrite(state):
        calls["rewrites"] += 1
        return {"rewrite_status": "invalid_output", "rewrite_error": "invalid_structured_response"}

    graph = create_graph(
        node_overrides={
            "understand_query": lambda state: {
                "standalone_query": state["original_query"],
                "retrieval_query": state["original_query"],
            },
            "retrieve_documents": retrieve,
            "grade_evidence": grade,
            "rewrite_query": rewrite,
        }
    )

    result = graph.invoke(_state())

    assert calls == {"retrievals": 1, "rewrites": 1}
    assert result["attempt_count"] == 1
    assert result["execution_status"] == "rewrite_failed"
    assert result["termination_reason"] == "rewrite_invalid_output"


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


def _rewrite_state():
    state = _state()
    state.update(
        standalone_query="What is the leave policy?",
        retrieval_query="What is the leave policy?",
        attempt_count=1,
        evidence_assessment="insufficient",
        evidence_status="insufficient",
        missing_information=["carry-forward limit"],
        relevance_results=[
            {
                "chunk_id": "chunk-1",
                "classification": "partially_relevant",
                "rationale": "Provides entitlement only.",
                "supported_facts": ["24 days"],
                "missing_information": ["carry-forward limit"],
            }
        ],
        retrieval_attempt_history=[
            {
                "attempt": 1,
                "query": "What is the leave policy?",
                "rewriting_reason": "",
                "retrieval_status": "succeeded",
                "relevance_assessment": "insufficient",
                "missing_information": ["carry-forward limit"],
            }
        ],
    )
    return state


def _mock_rewrite(monkeypatch, raw_result=None, error=None):
    llm = FakeLLM(raw_result, error)
    monkeypatch.setattr(nodes, "create_llm", lambda *args, **kwargs: llm)
    return llm


def test_rewrite_uses_structured_output_and_evidence_gap(monkeypatch):
    llm = _mock_rewrite(
        monkeypatch,
        {"rewritten_query": "annual leave carry-forward limit"},
    )
    state = _rewrite_state()

    update = nodes.rewrite_query(state)

    assert update["rewrite_status"] == "valid"
    assert update["retrieval_query"] == "annual leave carry-forward limit"
    assert update["rewriting_reason"] == "Insufficient evidence; missing: carry-forward limit"
    assert "chunk-1" in llm.calls[0][1]["result_summary"]
    assert "24 days" not in llm.calls[0][1]["result_summary"]
    assert state["attempt_count"] == 1
    assert "attempt_count" not in update


def test_invalid_rewrite_response_fails_explicitly(monkeypatch):
    _mock_rewrite(monkeypatch, {"unexpected": "shape"})

    update = nodes.rewrite_query(_rewrite_state())

    assert update["rewrite_status"] == "invalid_output"
    assert "retrieval_query" not in update


def test_empty_rewritten_query_fails_explicitly(monkeypatch):
    _mock_rewrite(monkeypatch, {"rewritten_query": "   "})

    update = nodes.rewrite_query(_rewrite_state())

    assert update["rewrite_status"] == "empty_query"
    assert "retrieval_query" not in update


def test_duplicate_rewritten_query_fails_explicitly(monkeypatch):
    _mock_rewrite(monkeypatch, {"rewritten_query": "what is the leave policy!!!"})

    update = nodes.rewrite_query(_rewrite_state())

    assert update["rewrite_status"] == "duplicate"
    assert "retrieval_query" not in update


def test_rewrite_gemini_exception_fails_explicitly(monkeypatch):
    _mock_rewrite(monkeypatch, error=TimeoutError("Gemini timed out"))

    update = nodes.rewrite_query(_rewrite_state())

    assert update["rewrite_status"] == "error"
    assert update["rewrite_error"] == "TimeoutError"
    assert "retrieval_query" not in update


def test_retrieval_exception_is_a_single_counted_terminal_attempt(monkeypatch):
    state = _state()
    monkeypatch.setattr(
        nodes.rag_service,
        "retrieve_documents",
        lambda *args: (_ for _ in ()).throw(TimeoutError("database down")),
    )
    graph = create_graph(
        node_overrides={
            "understand_query": lambda value: {
                "standalone_query": value["original_query"],
                "retrieval_query": value["original_query"],
            }
        }
    )

    result = graph.invoke(state)

    assert result["attempt_count"] == 1
    assert result["retrieval_status"] == "failed"
    assert result["retrieval_error"] == "TimeoutError"
    assert result["execution_status"] == "retrieval_failed"
    assert result["retrieval_attempt_history"][0]["query"] == state["original_query"]


def test_retrieval_guard_does_not_call_service_after_attempt_limit(monkeypatch):
    state = _state()
    state["attempt_count"] = state["max_attempts"]
    state["standalone_query"] = state["original_query"]

    def unexpected_retrieval(*args):
        raise AssertionError("retrieval service must not be called after the limit")

    monkeypatch.setattr(nodes.rag_service, "retrieve_documents", unexpected_retrieval)

    update = nodes.retrieve_documents(state)

    assert update["retrieval_status"] == "limit_reached"
    assert "attempt_count" not in update
    assert state["attempt_count"] == 3


def test_new_request_starts_with_a_fresh_retry_counter():
    first = _state()
    first["attempt_count"] = 3
    first["retrieval_attempt_history"] = [
        {
            "attempt": 3,
            "query": "old query",
            "rewriting_reason": "",
            "retrieval_status": "succeeded",
            "relevance_assessment": "insufficient",
            "missing_information": ["limit"],
        }
    ]

    second = _state()

    assert second["attempt_count"] == 0
    assert second["retrieval_attempt_history"] == []
    assert first["attempt_count"] == 3


def test_retry_configuration_cannot_exceed_three_attempts():
    try:
        initialize_state(
            session_id="session-1",
            request_id="request-1",
            original_query="question",
            model_id="gemini-3.6-flash",
            max_attempts=4,
        )
    except ValueError as exc:
        assert "between 1 and 3" in str(exc)
    else:
        raise AssertionError("four retrieval attempts must be rejected")

