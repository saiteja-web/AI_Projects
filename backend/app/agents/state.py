"""Typed, JSON-safe state shared by the LangGraph nodes.

Every field is overwritten by its owning node or initialized once by
``initialize_state``. The initial graph is sequential and has no concurrent
writers, so it needs no ``Annotated`` reducers. In particular, retrieved and
graded evidence replace the previous values instead of being accumulated.
"""

from typing import Any, Literal, TypedDict

MAX_RETRIEVAL_ATTEMPTS = 3


class ChatHistoryItem(TypedDict):
    role: str
    content: str


class RetrievedChunk(TypedDict):
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    score: float | None


class SynthesisEvidence(TypedDict):
    chunk_id: str
    text: str
    synthesis_text: str
    metadata: dict[str, Any]
    score: float | None


class GroundingClaim(TypedDict):
    claim: str
    evidence_ids: list[str]


class RelevanceResult(TypedDict):
    chunk_id: str
    classification: Literal["relevant", "partially_relevant", "irrelevant"]
    rationale: str
    supported_facts: list[str]
    missing_information: list[str]


class Citation(TypedDict):
    page: int
    section: str


class RetrievalAttempt(TypedDict):
    attempt: int
    query: str
    rewriting_reason: str
    retrieval_status: Literal["succeeded", "failed"]
    relevance_assessment: str
    missing_information: list[str]


class AgenticRAGState(TypedDict, total=False):
    """Complete workflow state; nodes return partial dictionaries of updates.

    Ownership/flow (all updates overwrite the prior value):

    - ``session_id``, ``request_id``, ``original_query``, ``chat_history``,
      ``model_id``, ``max_attempts``: request initialization. The current nodes
      consume original query/history in query understanding and session/model
      in retrieval and grading. Request ID is reserved for the request-scoped
      checkpoint thread; max attempts is reserved for the retry router.
    - ``standalone_query``: written by ``understand_query``; read by retrieval
      and grading.
    - ``retrieval_query``: initialized from the standalone query and then
      replaced by ``rewrite_query``; consumed by retrieval.
    - ``attempt_count``, ``retrieved_chunks``, ``retrieval_status``,
      ``retrieval_error``, and ``retrieval_attempt_history``: written by
      retrieval. The counter starts at zero and increments once per actual
      retrieval-service call, including a failed call.
    - ``rewriting_reason`` and ``rewrite_status``/``rewrite_error``: written
      by rewriting. Rewriting does not modify the retrieval attempt counter.
    - ``relevant_chunks``, per-class chunk ID lists, ``relevance_results``,
      ``missing_information``, ``conflict_description``,
      ``evidence_assessment``, ``evidence_status``, ``grading_status``, and
      ``evidence_sufficient``: written by grading; consumed by routing and
      later answer/review nodes. These replace prior evaluation data.
    - ``answer``, ``answer_evidence``, ``citations``, and answer/citation
      statuses: written by answer generation. ``answer_evidence`` records the
      exact serialized context sent to LlamaIndex synthesis.
    - Grounding assessment, claims, gaps, and status: written by grounding
      verification. Invalid citations or model output cannot route to complete.
    - ``review_id``, reason, status, decision/comment and ``answer_approved``:
      written by review preparation/review nodes. The review ID is deterministic
      for this session/request and survives interrupt-node replay.
    - ``execution_status``: initialized as pending, set to running by query
      understanding, awaiting_review before the interrupt, and finalized by a
      terminal node after graph routing.
    - ``termination_reason``: written once by the selected terminal node.
    """

    session_id: str
    request_id: str
    original_query: str
    standalone_query: str
    retrieval_query: str
    chat_history: list[ChatHistoryItem]
    model_id: str
    attempt_count: int
    max_attempts: int
    retrieval_status: Literal["not_run", "succeeded", "failed", "limit_reached"]
    retrieval_error: str
    retrieval_attempt_history: list[RetrievalAttempt]
    rewriting_reason: str
    rewrite_status: Literal[
        "not_run", "valid", "invalid_output", "empty_query", "duplicate", "error"
    ]
    rewrite_error: str
    retrieved_chunks: list[RetrievedChunk]
    relevant_chunks: list[RetrievedChunk]
    relevance_results: list[RelevanceResult]
    relevant_chunk_ids: list[str]
    partially_relevant_chunk_ids: list[str]
    irrelevant_chunk_ids: list[str]
    missing_information: list[str]
    conflict_description: str
    evidence_assessment: Literal[
        "not_evaluated", "sufficient", "insufficient", "conflicting"
    ]
    evidence_status: Literal[
        "not_evaluated", "sufficient", "insufficient", "conflicting", "grading_failed"
    ]
    grading_status: Literal[
        "pending", "valid", "empty_retrieval", "invalid_input", "invalid_output", "error"
    ]
    grading_error: str
    evidence_sufficient: bool
    answer: str
    answer_evidence: list[SynthesisEvidence]
    answer_generation_status: Literal["not_run", "succeeded", "error"]
    answer_generation_error: str
    citations: list[Citation]
    citation_validation_status: Literal["not_run", "valid", "invalid"]
    citation_validation_errors: list[str]
    grounding_assessment: Literal[
        "not_evaluated", "verified", "partially_supported", "unsupported", "conflicting"
    ]
    grounding_verdict: Literal[
        "not_checked", "verified", "partially_supported", "unsupported", "conflicting"
    ]
    supported_claims: list[GroundingClaim]
    unsupported_claims: list[str]
    contradictory_claims: list[GroundingClaim]
    grounding_missing_information: list[str]
    grounding_retryable: bool
    grounding_status: Literal["not_run", "valid", "invalid_output", "error"]
    grounding_error: str
    rewrite_context: list[str]
    review_required: bool
    review_id: str
    review_reason: str
    review_decision: Literal["not_decided", "approve", "reject"]
    review_comment: str
    review_status: Literal[
        "not_required", "awaiting_review", "approved", "rejected", "invalid"
    ]
    answer_approved: bool
    termination_reason: str
    execution_status: Literal[
        "pending",
        "running",
        "rewrite_failed",
        "retrieval_failed",
        "sufficient_evidence",
        "insufficient_evidence",
        "conflicting_evidence",
        "grading_failed",
        "answer_generation_failed",
        "citation_validation_failed",
        "grounding_failed",
        "completed",
        "awaiting_review",
        "review_rejected",
        "review_failed",
    ]


def initialize_state(
    *,
    session_id: str,
    request_id: str,
    original_query: str,
    model_id: str,
    chat_history: list[ChatHistoryItem] | None = None,
    max_attempts: int = MAX_RETRIEVAL_ATTEMPTS,
) -> AgenticRAGState:
    """Validate request inputs and initialize every workflow field."""
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty string")
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("request_id must be a non-empty string")
    if not isinstance(original_query, str) or not original_query.strip():
        raise ValueError("original_query must be a non-empty string")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    if (
        not isinstance(max_attempts, int)
        or isinstance(max_attempts, bool)
        or max_attempts < 1
        or max_attempts > MAX_RETRIEVAL_ATTEMPTS
    ):
        raise ValueError(
            f"max_attempts must be between 1 and {MAX_RETRIEVAL_ATTEMPTS}"
        )

    history = [] if chat_history is None else chat_history
    if not isinstance(history, list):
        raise ValueError("chat_history must be a list")
    for item in history:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("role"), str)
            or not isinstance(item.get("content"), str)
        ):
            raise ValueError("each chat_history item requires string role and content")

    return {
        "session_id": session_id.strip(),
        "request_id": request_id.strip(),
        "original_query": original_query.strip(),
        "standalone_query": "",
        "retrieval_query": "",
        "chat_history": [
            {"role": item["role"], "content": item["content"]} for item in history
        ],
        "model_id": model_id.strip(),
        "attempt_count": 0,
        "max_attempts": max_attempts,
        "retrieval_status": "not_run",
        "retrieval_error": "",
        "retrieval_attempt_history": [],
        "rewriting_reason": "",
        "rewrite_status": "not_run",
        "rewrite_error": "",
        "retrieved_chunks": [],
        "relevant_chunks": [],
        "relevance_results": [],
        "relevant_chunk_ids": [],
        "partially_relevant_chunk_ids": [],
        "irrelevant_chunk_ids": [],
        "missing_information": [],
        "conflict_description": "",
        "evidence_assessment": "not_evaluated",
        "evidence_status": "not_evaluated",
        "grading_status": "pending",
        "grading_error": "",
        "evidence_sufficient": False,
        "answer": "",
        "answer_evidence": [],
        "answer_generation_status": "not_run",
        "answer_generation_error": "",
        "citations": [],
        "citation_validation_status": "not_run",
        "citation_validation_errors": [],
        "grounding_assessment": "not_evaluated",
        "grounding_verdict": "not_checked",
        "supported_claims": [],
        "unsupported_claims": [],
        "contradictory_claims": [],
        "grounding_missing_information": [],
        "grounding_retryable": False,
        "grounding_status": "not_run",
        "grounding_error": "",
        "rewrite_context": [],
        "review_required": False,
        "review_id": "",
        "review_reason": "",
        "review_decision": "not_decided",
        "review_comment": "",
        "review_status": "not_required",
        "answer_approved": False,
        "termination_reason": "",
        "execution_status": "pending",
    }


def validate_state(state: AgenticRAGState) -> None:
    """Reject incomplete or malformed inputs before a graph node uses them."""
    required_non_empty = ("session_id", "request_id", "original_query", "model_id")
    for key in required_non_empty:
        value = state.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"state field {key} must be a non-empty string")
    if not isinstance(state.get("chat_history"), list):
        raise ValueError("state field chat_history must be a list")
    for key in ("attempt_count", "max_attempts"):
        value = state.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"state field {key} must be an integer")
    if (
        state["attempt_count"] < 0
        or state["attempt_count"] > state["max_attempts"]
        or state["max_attempts"] < 1
        or state["max_attempts"] > MAX_RETRIEVAL_ATTEMPTS
    ):
        raise ValueError(
            "attempt_count must not exceed max_attempts, which must be between "
            f"1 and {MAX_RETRIEVAL_ATTEMPTS}"
        )
