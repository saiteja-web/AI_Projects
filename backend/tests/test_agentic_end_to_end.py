"""A complete simple-answer graph run with deterministic external-service mocks."""

from langgraph.checkpoint.memory import MemorySaver
from llama_index.core.schema import NodeWithScore, TextNode
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.agents import nodes
from app.agents import graph as graph_module
from app.agents.graph import create_graph
from app.agents.state import initialize_state
from app.routers import agentic_chat


class FakeStructuredLLM:
    def structured_predict(self, output_type, prompt, **kwargs):
        if output_type is nodes.EvidenceGradeResult:
            return output_type.model_validate({
                "overall_assessment": "sufficient",
                "chunk_grades": [{
                    "chunk_id": "policy-1", "classification": "relevant",
                    "rationale": "Directly states the leave allowance.",
                    "supported_facts": ["Employees receive 24 leave days."],
                    "missing_information": [],
                }],
                "relevant_chunk_ids": ["policy-1"],
                "partially_relevant_chunk_ids": [],
                "irrelevant_chunk_ids": [],
                "missing_information": [],
                "conflict_description": None,
            })
        if output_type is nodes.GroundingEvaluation:
            assert "Employees receive 24 leave days." in kwargs["evidence"]
            return output_type.model_validate({
                "overall_verdict": "verified",
                "supported_claims": [{
                    "claim": "Employees receive 24 leave days.",
                    "evidence_ids": ["policy-1"],
                }],
                "unsupported_claims": [],
                "contradictory_claims": [],
                "missing_information": [],
            })
        raise AssertionError(f"unexpected structured model: {output_type}")


def test_complete_retrieval_to_grounded_citation_workflow(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(graph_module, "_TRACER", provider.get_tracer("test-graph"))
    monkeypatch.setattr(agentic_chat, "_TRACER", provider.get_tracer("test-http"))
    evidence = NodeWithScore(
        node=TextNode(
            id_="policy-1",
            text="Employees receive 24 leave days.",
            metadata={"page": 4, "section": "Annual Leave"},
        ),
        score=0.9,
    )
    monkeypatch.setattr(nodes.rag_service, "retrieve_documents", lambda *args: [evidence])
    monkeypatch.setattr(nodes.rag_service, "generate_answer", lambda *args: {
        "answer": "Employees receive 24 leave days.",
        "sources": [{"page": 4, "section": "Annual Leave"}],
    })
    monkeypatch.setattr(nodes, "create_llm", lambda *args, **kwargs: FakeStructuredLLM())

    graph = create_graph(checkpointer=MemorySaver())
    state = initialize_state(
        session_id="session-e2e",
        request_id="request-e2e",
        original_query="How many annual leave days do employees receive?",
        model_id="gemini-test",
    )
    result = agentic_chat._invoke_graph(
        graph,
        state,
        {"configurable": {"thread_id": "session-e2e:request-e2e"}},
        "session-e2e",
        "request-e2e",
        "start",
    )

    assert result["attempt_count"] == 1
    assert result["execution_status"] == "completed"
    assert result["answer"] == "Employees receive 24 leave days."
    assert result["citations"] == [{"page": 4, "section": "Annual Leave"}]
    assert result["grounding_verdict"] == "verified"
    # Terminal checkpoint is compact after completion.
    assert result["answer_evidence"] == []
    assert result["retrieved_chunks"] == []
    spans = exporter.get_finished_spans()
    span_names = {span.name for span in spans}
    assert "agentic_rag.graph_execution" in span_names
    for node_name in (
        "retrieve_documents", "grade_evidence", "generate_answer", "verify_grounding"
    ):
        assert f"agentic_rag.node.{node_name}" in span_names
    retrieval_span = next(
        span for span in spans if span.name == "agentic_rag.node.retrieve_documents"
    )
    assert retrieval_span.attributes["agentic_rag.request_id"] == "request-e2e"
    assert retrieval_span.attributes["agentic_rag.session_id"] == "session-e2e"
    assert all("Employees receive 24 leave days." not in str(span.attributes) for span in spans)
