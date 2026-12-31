"""Bounded retrieval StateGraph construction, separate from node logic."""

from collections.abc import Callable, Mapping
import logging
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.errors import GraphInterrupt
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from . import nodes
from .diagnostics import safe_exception_traceback
from .state import AgenticRAGState

NodeFunction = Callable[[AgenticRAGState], Mapping[str, Any]]
_TRACER = trace.get_tracer("agentic_rag.langgraph")
logger = logging.getLogger(__name__)


def _traced_node(name: str, function: NodeFunction) -> NodeFunction:
    """Trace node timing and safe identifiers; never attach document text."""
    def invoke(state: AgenticRAGState) -> Mapping[str, Any]:
        with _TRACER.start_as_current_span(
            f"agentic_rag.node.{name}",
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            span.set_attribute("agentic_rag.node", name)
            for key in ("request_id", "session_id", "attempt_count", "model_id"):
                value = state.get(key)
                if value is not None:
                    span.set_attribute(f"agentic_rag.{key}", value)
            try:
                update = function(state)
            except GraphInterrupt:
                span.set_attribute("agentic_rag.interrupted", True)
                span.set_status(Status(StatusCode.OK))
                raise
            except Exception as exc:
                span.set_attribute("error.type", type(exc).__name__)
                span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                logger.error(
                    "Agentic RAG node exception request_id=%s session_id=%s stage=%s exception_class=%s\n%s",
                    state.get("request_id", "unknown"),
                    state.get("session_id", "unknown"),
                    name,
                    type(exc).__name__,
                    safe_exception_traceback(exc, state),
                )
                raise
            if "attempt_count" in update:
                span.set_attribute("agentic_rag.attempt_count", update["attempt_count"])
            if "evidence_status" in update:
                span.set_attribute("agentic_rag.evidence_status", update["evidence_status"])
            if "grounding_verdict" in update:
                span.set_attribute("agentic_rag.grounding_verdict", update["grounding_verdict"])
            if update.get("review_status") == "awaiting_review":
                span.set_attribute("agentic_rag.review_required", True)
            return update

    invoke.__name__ = f"traced_{name}"
    return invoke
Route = Literal[
    "sufficient_evidence",
    "insufficient_evidence",
    "grading_failed",
    "rewrite_query",
    "answer_generation_failed",
    "citation_validation_failed",
    "verify_grounding",
    "grounding_failed",
    "completed",
    "grounding_retry_exhausted",
    "conflict_draft",
    "prepare_review",
    "review_approved",
    "review_rejected",
    "review_failed",
]


def _route_after_retrieval(
    state: AgenticRAGState,
) -> Literal["grade", "retrieval_failed", "attempt_limit_reached"]:
    status = state.get("retrieval_status")
    if status == "succeeded":
        return "grade"
    if status == "limit_reached":
        return "attempt_limit_reached"
    return "retrieval_failed"


def _route_after_grading(state: AgenticRAGState) -> Route:
    status = state.get("evidence_status")
    if status not in {
        "sufficient",
        "insufficient",
        "conflicting",
        "grading_failed",
    }:
        raise ValueError("evidence_status must be set before conditional routing")
    if status == "sufficient":
        return "sufficient_evidence"
    if status == "conflicting":
        return "conflict_draft"
    if status == "grading_failed":
        return "grading_failed"
    if state["attempt_count"] < state["max_attempts"]:
        return "rewrite_query"
    return "insufficient_evidence"


def _route_after_conflict_draft(state: AgenticRAGState) -> Literal[
    "prepare_review", "answer_generation_failed", "citation_validation_failed"
]:
    if state.get("answer_generation_status") != "succeeded":
        return "answer_generation_failed"
    if state.get("citation_validation_status") != "valid":
        return "citation_validation_failed"
    return "prepare_review"


def _route_after_answer(state: AgenticRAGState) -> Literal[
    "answer_generation_failed", "citation_validation_failed", "verify_grounding"
]:
    if state.get("answer_generation_status") != "succeeded":
        return "answer_generation_failed"
    if state.get("citation_validation_status") != "valid":
        return "citation_validation_failed"
    return "verify_grounding"


def _route_after_grounding(state: AgenticRAGState) -> Literal[
    "completed", "prepare_review", "grounding_failed", "rewrite_query", "grounding_retry_exhausted"
]:
    if state.get("grounding_status") != "valid":
        return "grounding_failed"
    verdict = state.get("grounding_verdict")
    if verdict == "verified":
        return "completed"
    if verdict == "conflicting":
        return "prepare_review"
    if verdict in {"partially_supported", "unsupported"}:
        if state.get("grounding_retryable") and state["attempt_count"] < state["max_attempts"]:
            return "rewrite_query"
        return "grounding_retry_exhausted"
    return "grounding_failed"


def _route_after_review(state: AgenticRAGState) -> Literal[
    "review_approved", "review_rejected", "review_failed"
]:
    status = state.get("review_status")
    if status == "approved":
        return "review_approved"
    if status == "rejected":
        return "review_rejected"
    return "review_failed"


def _route_after_rewriting(
    state: AgenticRAGState,
) -> Literal["retrieve", "rewrite_failed"]:
    if state.get("rewrite_status") == "valid" and state.get("retrieval_query", "").strip():
        return "retrieve"
    return "rewrite_failed"


def _release_evidence() -> dict[str, Any]:
    """Keep final checkpoints compact once evidence is no longer needed."""
    return {
        "retrieved_chunks": [],
        "relevant_chunks": [],
        "answer_evidence": [],
    }


def _mark_completed(_: AgenticRAGState) -> dict[str, str]:
    return {
        **_release_evidence(),
        "execution_status": "completed",
        "termination_reason": "answer_grounded",
    }


def _mark_grounding_retry_exhausted(_: AgenticRAGState) -> dict[str, str]:
    return {
        **_release_evidence(),
        "execution_status": "insufficient_evidence",
        "termination_reason": "grounding_retry_budget_exhausted",
    }


def _mark_answer_generation_failed(_: AgenticRAGState) -> dict[str, str]:
    return {
        **_release_evidence(),
        "execution_status": "answer_generation_failed",
        "termination_reason": "answer_generation_failed",
    }


def _mark_citation_validation_failed(_: AgenticRAGState) -> dict[str, str]:
    return {
        **_release_evidence(),
        "execution_status": "citation_validation_failed",
        "termination_reason": "citation_validation_failed",
    }


def _mark_grounding_failed(_: AgenticRAGState) -> dict[str, str]:
    return {
        **_release_evidence(),
        "execution_status": "grounding_failed",
        "termination_reason": "grounding_failed",
    }


def _mark_review_approved(_: AgenticRAGState) -> dict[str, str]:
    return {
        **_release_evidence(),
        "execution_status": "completed",
        "termination_reason": "reviewer_approved",
    }


def _mark_review_rejected(_: AgenticRAGState) -> dict[str, str]:
    return {
        **_release_evidence(),
        "execution_status": "review_rejected",
        "termination_reason": "reviewer_rejected",
    }


def _mark_review_failed(_: AgenticRAGState) -> dict[str, str]:
    return {
        **_release_evidence(),
        "execution_status": "review_failed",
        "termination_reason": "invalid_review_decision",
    }


def _mark_insufficient(state: AgenticRAGState) -> dict[str, str]:
    reason = (
        "max_retrieval_attempts_reached"
        if state["attempt_count"] >= state["max_attempts"]
        else "evidence_insufficient"
    )
    return {
        **_release_evidence(),
        "execution_status": "insufficient_evidence",
        "termination_reason": reason,
    }


def _mark_grading_failed(_: AgenticRAGState) -> dict[str, str]:
    return {
        **_release_evidence(),
        "execution_status": "grading_failed",
        "termination_reason": "grading_failed",
    }


def _mark_retrieval_failed(_: AgenticRAGState) -> dict[str, str]:
    return {
        **_release_evidence(),
        "execution_status": "retrieval_failed",
        "termination_reason": "retrieval_failed",
    }


def _mark_rewrite_failed(state: AgenticRAGState) -> dict[str, str]:
    return {
        **_release_evidence(),
        "execution_status": "rewrite_failed",
        "termination_reason": f"rewrite_{state.get('rewrite_status', 'failed')}",
    }


def create_graph(
    *,
    checkpointer: Any = None,
    node_overrides: Mapping[str, NodeFunction] | None = None,
):
    """Build and compile the bounded understand/retrieve/grade/rewrite graph.

    ``node_overrides`` is a small test seam for deterministic node behavior.
    It does not change the production node implementations or graph edges.
    """
    graph_nodes: dict[str, NodeFunction] = {
        "understand_query": nodes.understand_query,
        "retrieve_documents": nodes.retrieve_documents,
        "grade_evidence": nodes.grade_evidence,
        "rewrite_query": nodes.rewrite_query,
        "generate_answer": nodes.generate_answer,
        "verify_grounding": nodes.verify_grounding,
        "generate_conflict_draft": nodes.generate_answer,
        "prepare_review": nodes.prepare_review,
        "human_review": nodes.human_review,
    }
    if node_overrides:
        unknown = set(node_overrides) - set(graph_nodes)
        if unknown:
            raise ValueError(f"Unknown graph node override(s): {sorted(unknown)}")
        graph_nodes.update(node_overrides)

    builder = StateGraph(AgenticRAGState)
    for name, function in graph_nodes.items():
        builder.add_node(name, _traced_node(name, function))
    builder.add_node("completed_terminal", _mark_completed)
    builder.add_node("grounding_retry_exhausted_terminal", _mark_grounding_retry_exhausted)
    builder.add_node("answer_generation_failed_terminal", _mark_answer_generation_failed)
    builder.add_node("citation_validation_failed_terminal", _mark_citation_validation_failed)
    builder.add_node("grounding_failed_terminal", _mark_grounding_failed)
    builder.add_node("review_approved_terminal", _mark_review_approved)
    builder.add_node("review_rejected_terminal", _mark_review_rejected)
    builder.add_node("review_failed_terminal", _mark_review_failed)
    builder.add_node("insufficient_evidence_terminal", _mark_insufficient)
    builder.add_node("grading_failed_terminal", _mark_grading_failed)
    builder.add_node("retrieval_failed_terminal", _mark_retrieval_failed)
    builder.add_node("rewrite_failed_terminal", _mark_rewrite_failed)

    builder.add_edge(START, "understand_query")
    builder.add_edge("understand_query", "retrieve_documents")
    builder.add_conditional_edges(
        "retrieve_documents",
        _route_after_retrieval,
        {
            "grade": "grade_evidence",
            "retrieval_failed": "retrieval_failed_terminal",
            "attempt_limit_reached": "insufficient_evidence_terminal",
        },
    )
    builder.add_conditional_edges(
        "grade_evidence",
        _route_after_grading,
        {
            "sufficient_evidence": "generate_answer",
            "insufficient_evidence": "insufficient_evidence_terminal",
            "conflict_draft": "generate_conflict_draft",
            "grading_failed": "grading_failed_terminal",
            "rewrite_query": "rewrite_query",
        },
    )
    builder.add_conditional_edges(
        "generate_conflict_draft",
        _route_after_conflict_draft,
        {
            "prepare_review": "prepare_review",
            "answer_generation_failed": "answer_generation_failed_terminal",
            "citation_validation_failed": "citation_validation_failed_terminal",
        },
    )
    builder.add_edge("prepare_review", "human_review")
    builder.add_conditional_edges(
        "human_review",
        _route_after_review,
        {
            "review_approved": "review_approved_terminal",
            "review_rejected": "review_rejected_terminal",
            "review_failed": "review_failed_terminal",
        },
    )
    builder.add_conditional_edges(
        "generate_answer",
        _route_after_answer,
        {
            "answer_generation_failed": "answer_generation_failed_terminal",
            "citation_validation_failed": "citation_validation_failed_terminal",
            "verify_grounding": "verify_grounding",
        },
    )
    builder.add_conditional_edges(
        "verify_grounding",
        _route_after_grounding,
        {
            "completed": "completed_terminal",
            "prepare_review": "prepare_review",
            "grounding_failed": "grounding_failed_terminal",
            "rewrite_query": "rewrite_query",
            "grounding_retry_exhausted": "grounding_retry_exhausted_terminal",
        },
    )
    builder.add_conditional_edges(
        "rewrite_query",
        _route_after_rewriting,
        {
            "retrieve": "retrieve_documents",
            "rewrite_failed": "rewrite_failed_terminal",
        },
    )
    builder.add_edge("completed_terminal", END)
    builder.add_edge("grounding_retry_exhausted_terminal", END)
    builder.add_edge("answer_generation_failed_terminal", END)
    builder.add_edge("citation_validation_failed_terminal", END)
    builder.add_edge("grounding_failed_terminal", END)
    builder.add_edge("review_approved_terminal", END)
    builder.add_edge("review_rejected_terminal", END)
    builder.add_edge("review_failed_terminal", END)
    builder.add_edge("insufficient_evidence_terminal", END)
    builder.add_edge("grading_failed_terminal", END)
    builder.add_edge("retrieval_failed_terminal", END)
    builder.add_edge("rewrite_failed_terminal", END)
    return builder.compile(checkpointer=checkpointer)
