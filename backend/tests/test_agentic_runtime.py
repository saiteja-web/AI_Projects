"""PostgreSQL runtime wiring and checkpointed human-review graph tests."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.agents import runtime
from app.agents.graph import _traced_node, create_graph
from app.agents.state import initialize_state


def test_psycopg_conninfo_converts_async_sqlalchemy_url():
    result = runtime.psycopg_conninfo(
        "postgresql+asyncpg://user:pass@db.example:5433/rag?sslmode=require"
    )
    assert result.startswith("postgresql://user:pass@db.example:5433/rag")
    assert "sslmode=require" in result


@pytest.mark.asyncio
async def test_checkpointer_pool_setup_and_cleanup(monkeypatch):
    calls = []

    class FakePool:
        def __init__(self, **kwargs):
            calls.append(("pool", kwargs))

        def open(self, wait=False):
            calls.append(("open", wait))

        def close(self):
            calls.append(("close",))

    class FakeSaver:
        def __init__(self, pool):
            self.pool = pool

        def setup(self):
            calls.append(("setup",))

    fake_graph = object()
    monkeypatch.setattr(runtime, "ConnectionPool", FakePool)
    monkeypatch.setattr(runtime, "PostgresSaver", FakeSaver)
    monkeypatch.setattr(runtime, "create_graph", lambda checkpointer: fake_graph)
    opened = await runtime.open_agentic_runtime("postgresql+asyncpg://u:p@localhost/db")
    assert opened.graph is fake_graph
    assert calls[0][1]["kwargs"]["autocommit"] is True
    assert calls[0][1]["kwargs"]["prepare_threshold"] == 0
    assert calls.count(("setup",)) == 1
    await runtime.close_agentic_runtime(opened)
    assert calls[-1] == ("close",)


def _conflict_graph():
    def understand(state):
        return {"standalone_query": state["original_query"], "retrieval_query": state["original_query"]}

    def retrieve(state):
        return {"attempt_count": 1, "retrieval_status": "succeeded", "retrieved_chunks": []}

    def grade(state):
        chunk = {"chunk_id": "a", "text": "One policy says 10 days.", "metadata": {"page": 1, "section": "Leave"}, "score": .8}
        return {
            "evidence_status": "conflicting", "evidence_assessment": "conflicting",
            "conflict_description": "Two policies disagree.", "relevant_chunks": [chunk],
            "relevant_chunk_ids": ["a"], "partially_relevant_chunk_ids": [],
        }

    def answer(state):
        return {
            "answer": "The carry-forward cap is 10 days.",
            "answer_generation_status": "succeeded",
            "citation_validation_status": "valid",
            "citations": [{"page": 1, "section": "Leave"}],
            "answer_evidence": [{"chunk_id": "a", "text": "One policy says 10 days.", "synthesis_text": "One policy says 10 days.", "metadata": {"page": 1, "section": "Leave"}, "score": .8}],
        }

    return create_graph(
        checkpointer=MemorySaver(),
        node_overrides={
            "understand_query": understand,
            "retrieve_documents": retrieve,
            "grade_evidence": grade,
            "generate_conflict_draft": answer,
        },
    )


def _initial(request_id=None):
    return initialize_state(
        session_id="s1",
        request_id=request_id or str(uuid4()),
        original_query="What is the leave carry-forward cap?",
        model_id="gemini-test",
    )


def test_conflict_interrupt_payload_checkpoint_and_thread_isolation():
    graph = _conflict_graph()
    one, two = _initial("request-1"), _initial("request-2")
    cfg_one = {"configurable": {"thread_id": runtime.make_thread_id("s1", "request-1")}}
    cfg_two = {"configurable": {"thread_id": runtime.make_thread_id("s1", "request-2")}}
    result = graph.invoke(one, cfg_one)
    assert result["execution_status"] == "awaiting_review"
    assert result["review_required"]
    task_interrupt = result["__interrupt__"][0]
    payload = task_interrupt.value
    assert payload["review_id"] == result["review_id"]
    assert payload["original_question"] == one["original_query"]
    assert payload["draft_answer"] == "The carry-forward cap is 10 days."
    assert payload["relevant_evidence"][0]["chunk_id"] == "a"
    assert payload["citations"] == [{"page": 1, "section": "Leave"}]
    assert payload["available_decisions"] == ["approve", "reject"]
    snapshot = graph.get_state(cfg_one)
    assert "human_review" in snapshot.next
    assert snapshot.values["request_id"] == "request-1"

    # Starting another request under the same conversation creates a separate
    # checkpoint namespace and cannot overwrite the first interrupted run.
    graph.invoke(two, cfg_two)
    assert graph.get_state(cfg_two).values["request_id"] == "request-2"
    assert graph.get_state(cfg_one).values["review_id"] == result["review_id"]


@pytest.mark.parametrize("decision, expected", [("approve", "completed"), ("reject", "review_rejected")])
def test_resume_approval_and_rejection_are_checkpointed(decision, expected):
    graph = _conflict_graph()
    state = _initial("request-resume")
    config = {"configurable": {"thread_id": runtime.make_thread_id("s1", "request-resume")}}
    graph.invoke(state, config)
    result = graph.invoke(Command(resume={"decision": decision, "comment": "checked"}), config)
    assert result["execution_status"] == expected
    assert result["review_decision"] == decision
    if decision == "approve":
        assert result["answer_approved"]
        assert result["answer"] == "The carry-forward cap is 10 days."
        assert result["citations"] == [{"page": 1, "section": "Leave"}]
    else:
        assert result["answer"] == ""
        assert result["citations"] == []


def test_invalid_resume_payload_fails_closed():
    graph = _conflict_graph()
    state = _initial("request-invalid")
    config = {"configurable": {"thread_id": runtime.make_thread_id("s1", "request-invalid")}}
    graph.invoke(state, config)
    result = graph.invoke(Command(resume={"decision": "maybe"}), config)
    assert result["execution_status"] == "review_failed"
    assert not result["answer_approved"]


def test_resume_on_noninterrupted_thread_is_not_accepted():
    graph = create_graph(
        checkpointer=MemorySaver(),
        node_overrides={
            "understand_query": lambda s: {"standalone_query": s["original_query"]},
            "retrieve_documents": lambda s: {"attempt_count": 1, "retrieval_status": "succeeded"},
            "grade_evidence": lambda s: {"evidence_status": "insufficient"},
        },
    )
    config = {"configurable": {"thread_id": "normal-thread"}}
    graph.invoke(_initial("normal-request"), config)
    snapshot = graph.get_state(config)
    assert "human_review" not in snapshot.next


def test_interrupt_node_span_records_pause_without_evidence_content(monkeypatch):
    import app.agents.graph as graph_module

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(graph_module, "_TRACER", provider.get_tracer("review-test"))
    graph = _conflict_graph()
    graph.invoke(
        _initial("request-trace-review"),
        {"configurable": {"thread_id": "trace-review-thread"}},
    )
    span = next(
        item for item in exporter.get_finished_spans()
        if item.name == "agentic_rag.node.human_review"
    )
    assert span.attributes["agentic_rag.interrupted"] is True
    assert span.attributes["agentic_rag.request_id"] == "request-trace-review"
    assert "One policy says 10 days." not in str(span.attributes)


def test_node_exception_logs_complete_redacted_traceback(caplog):
    private_query = "private conversation phrase"
    api_key = "AIza123456789012345678901234567890"

    def fail(_state):
        raise RuntimeError(f"provider rejected {private_query}; key={api_key}")

    traced = _traced_node("understand_query", fail)
    state = _initial("request-safe-diagnostics")
    state["original_query"] = private_query

    with pytest.raises(RuntimeError):
        with caplog.at_level("ERROR", logger="app.agents.graph"):
            traced(state)

    assert "stage=understand_query" in caplog.text
    assert "exception_class=RuntimeError" in caplog.text
    assert "Traceback (most recent call last)" in caplog.text
    assert "RuntimeError: provider rejected [REDACTED]" in caplog.text
    assert private_query not in caplog.text
    assert api_key not in caplog.text
