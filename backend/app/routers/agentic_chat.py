"""Additive Agentic RAG and local development review endpoints.

The existing /api/chat contract remains available. This router exposes the
checkpointed graph without requiring frontend changes or claiming reviewer auth.
"""

import logging
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from langgraph.types import Command
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.diagnostics import safe_exception_traceback
from app.agents.runtime import AgenticRuntime, make_thread_id
from app.agents.state import initialize_state
from app.core.config import settings
from app.core.database import get_db
from app.models.schemas import AgenticChatResponse, ChatRequest, ReviewResumeRequest
from app.services import agentic_request_service

router = APIRouter(prefix="/api", tags=["agentic-rag"])
RECENT_HISTORY_MESSAGES = 12
_TRACER = trace.get_tracer("agentic_rag.http")
logger = logging.getLogger(__name__)


def _runtime(request: Request) -> AgenticRuntime:
    runtime = getattr(request.app.state, "agentic_runtime", None)
    if runtime is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agentic RAG runtime is not initialized",
        )
    return runtime


def _config(session_id: UUID, request_id: UUID) -> dict:
    return {"configurable": {"thread_id": make_thread_id(session_id, request_id)}}


def _invoke_graph(graph, graph_input, config, session_id: UUID, request_id: UUID, mode: str):
    """Create a safe graph-level span around invoke/resume operations."""
    with _TRACER.start_as_current_span(
        "agentic_rag.graph_execution",
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        span.set_attribute("agentic_rag.session_id", str(session_id))
        span.set_attribute("agentic_rag.request_id", str(request_id))
        span.set_attribute("agentic_rag.execution_mode", mode)
        try:
            result = graph.invoke(graph_input, config)
        except Exception as exc:
            span.set_attribute("error.type", type(exc).__name__)
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise
        execution_status = result.get("execution_status", "awaiting_review" if result.get("__interrupt__") else "unknown")
        span.set_attribute("agentic_rag.execution_status", execution_status)
        return result


def _is_interrupted(snapshot) -> bool:
    if "human_review" not in snapshot.next:
        return False
    return any(task.interrupts for task in snapshot.tasks)


def _cached_response(record, session_id: UUID, answer: str = "", sources: list[dict] | None = None) -> AgenticChatResponse:
    status_value = {
        "completed": "completed",
        "review_approved": "review_approved",
        "review_rejected": "review_rejected",
        "insufficient_evidence": "insufficient_evidence",
        "awaiting_review": "awaiting_review",
    }.get(record.status, "failed")
    return AgenticChatResponse(
        answer=answer if status_value != "awaiting_review" else "",
        sources=(sources or []) if status_value != "awaiting_review" else [],
        session_id=session_id,
        status=status_value,
        request_id=record.request_id,
        review_id=record.review_id if status_value == "awaiting_review" else None,
    )


async def _record_response(db: AsyncSession, record, session_id: UUID) -> AgenticChatResponse:
    answer, sources = await agentic_request_service.cached_response(db, record)
    return _cached_response(record, session_id, answer, sources)


def _interrupt_payload(snapshot) -> dict | None:
    for task in snapshot.tasks:
        for pending in task.interrupts:
            return pending.value
    return None


async def _pending_response(runtime, record, session_id: UUID) -> AgenticChatResponse:
    snapshot = await run_in_threadpool(
        runtime.graph.get_state, _config(session_id, record.request_id)
    )
    if (
        not _is_interrupted(snapshot)
        or snapshot.values.get("session_id") != str(session_id)
        or snapshot.values.get("request_id") != str(record.request_id)
        or snapshot.values.get("review_id") != str(record.review_id)
    ):
        raise HTTPException(status_code=409, detail="review checkpoint is no longer pending")
    return AgenticChatResponse(
        answer="",
        sources=[],
        session_id=session_id,
        status="awaiting_review",
        request_id=record.request_id,
        review_id=record.review_id,
        review_payload=_interrupt_payload(snapshot),
    )


async def _session_exists(db: AsyncSession, session_id: UUID) -> None:
    from app.models.db_models import Session

    result = await db.execute(select(Session).where(Session.id == session_id))
    if result.scalars().first() is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id} not found",
        )


async def _persist_terminal(
    db: AsyncSession, result: dict, request_id: UUID, query: str
) -> AgenticChatResponse:
    execution = result.get("execution_status")
    session_id = UUID(result["session_id"])
    if execution == "completed":
        answer = result.get("answer", "")
        sources = result.get("citations", [])
        final_status = "review_approved" if result.get("answer_approved") else "completed"
    elif execution == "review_rejected":
        answer = "This draft was not approved. Please clarify the question or provide more information."
        sources = []
        final_status = "review_rejected"
    elif execution == "insufficient_evidence":
        answer = "I could not find enough supporting evidence in the uploaded document to answer this question."
        sources = []
        final_status = "insufficient_evidence"
    else:
        stage_error = next(
            (
                result.get(field)
                for field in (
                    "understanding_error",
                    "retrieval_error",
                    "grading_error",
                    "rewrite_error",
                    "answer_generation_error",
                    "grounding_error",
                )
                if result.get(field)
            ),
            "",
        )
        logger.error(
            "Agentic RAG terminal failure request_id=%s execution_status=%s termination_reason=%s stage_error=%s",
            request_id,
            execution or "missing",
            result.get("termination_reason", ""),
            stage_error,
        )
        await agentic_request_service.fail(db, request_id=request_id)
        return AgenticChatResponse(
            answer="",
            sources=[],
            session_id=session_id,
            status="failed",
            request_id=request_id,
        )

    record = await agentic_request_service.finish(
        db,
        request_id=request_id,
        query=query,
        final_status=final_status,
        answer=answer,
        sources=sources,
        persist_messages=True,
    )
    return await _record_response(db, record, session_id)


@router.post("/agentic-chat", response_model=AgenticChatResponse)
async def agentic_chat(
    request: ChatRequest,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
) -> AgenticChatResponse:
    """Run one request-scoped graph and persist only a terminal result."""
    await _session_exists(db, request.session_id)
    runtime = _runtime(http_request)
    request_id = request.request_id or uuid4()
    try:
        record, created = await agentic_request_service.reserve(
            db,
            request_id=request_id,
            session_id=request.session_id,
            query=request.query,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if record.session_id != request.session_id:
        raise HTTPException(status_code=409, detail="request_id is already associated with another request")
    if not created:
        if record.status in {
            "completed", "review_approved", "review_rejected",
            "insufficient_evidence", "awaiting_review",
        }:
            if record.status == "awaiting_review":
                return await _pending_response(runtime, record, request.session_id)
            return await _record_response(db, record, request.session_id)
        if record.status == "running":
            config = _config(request.session_id, request_id)
            try:
                snapshot = await run_in_threadpool(runtime.graph.get_state, config)
            except Exception:
                snapshot = None
            if snapshot is not None and _is_interrupted(snapshot):
                review_id = UUID(snapshot.values["review_id"])
                await agentic_request_service.mark_awaiting_review(
                    db, request_id=request_id, review_id=review_id
                )
                return await _pending_response(runtime, record, request.session_id)
            if snapshot is not None and not snapshot.next and snapshot.values.get("execution_status"):
                return await _persist_terminal(db, snapshot.values, request_id, request.query)
        raise HTTPException(status_code=409, detail="request is already in progress or failed")

    history = await agentic_request_service.get_agentic_history(
        db, str(request.session_id)
    )
    graph_state = initialize_state(
        session_id=str(request.session_id),
        request_id=str(request_id),
        original_query=request.query,
        model_id=request.model_id or settings.default_llm_model,
        chat_history=[
            {"role": item.role, "content": item.content}
            for item in history[-RECENT_HISTORY_MESSAGES:]
        ],
    )
    config = _config(request.session_id, request_id)
    try:
        result = await run_in_threadpool(
            _invoke_graph,
            runtime.graph,
            graph_state,
            config,
            request.session_id,
            request_id,
            "start",
        )
    except Exception as exc:
        logger.error(
            "Agentic RAG graph invocation exception request_id=%s session_id=%s stage=graph_execution exception_class=%s\n%s",
            request_id,
            request.session_id,
            type(exc).__name__,
            safe_exception_traceback(exc, graph_state),
        )
        await agentic_request_service.fail(db, request_id=request_id)
        raise HTTPException(
            status_code=500,
            detail=f"Agentic RAG execution failed ({type(exc).__name__})",
        ) from exc

    if result.get("__interrupt__"):
        try:
            review_id = UUID(result.get("review_id", ""))
            await agentic_request_service.mark_awaiting_review(
                db, request_id=request_id, review_id=review_id
            )
        except (ValueError, TypeError) as exc:
            await agentic_request_service.fail(db, request_id=request_id)
            raise HTTPException(status_code=500, detail="Graph returned an invalid review state") from exc
        return AgenticChatResponse(
            answer="",
            sources=[],
            session_id=request.session_id,
            status="awaiting_review",
            request_id=request_id,
            review_id=review_id,
            review_payload=result["__interrupt__"][0].value,
        )
    return await _persist_terminal(db, result, request_id, request.query)


@router.get("/review/{review_id}", response_model=AgenticChatResponse)
async def get_review_payload(
    review_id: UUID,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
    session_id: UUID = Query(...),
    request_id: UUID = Query(...),
) -> AgenticChatResponse:
    """Fetch the persisted interrupt payload using its session association."""
    await _session_exists(db, session_id)
    runtime = _runtime(http_request)
    record = await agentic_request_service.get(db, request_id=request_id)
    if record is None or record.session_id != session_id or record.review_id != review_id:
        raise HTTPException(status_code=404, detail="Review request not found")
    if record.status != "awaiting_review":
        raise HTTPException(status_code=409, detail="review is not awaiting a decision")
    return await _pending_response(runtime, record, session_id)


@router.post("/review/resume", response_model=AgenticChatResponse)
async def resume_review(
    decision: ReviewResumeRequest,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
) -> AgenticChatResponse:
    """Resume only the interrupted thread associated with this session/request."""
    await _session_exists(db, decision.session_id)
    runtime = _runtime(http_request)
    record = await agentic_request_service.get(db, request_id=decision.request_id)
    if (
        record is None
        or record.session_id != decision.session_id
        or record.review_id != decision.review_id
    ):
        raise HTTPException(status_code=404, detail="Review request not found")
    if record.status in {"completed", "review_approved", "review_rejected"}:
        if record.review_decision != decision.decision:
            raise HTTPException(status_code=409, detail="review already resolved with another decision")
        return await _record_response(db, record, decision.session_id)
    if record.status == "resuming":
        config = _config(decision.session_id, decision.request_id)
        try:
            snapshot = await run_in_threadpool(runtime.graph.get_state, config)
        except Exception:
            snapshot = None
        if (
            snapshot is not None
            and not snapshot.next
            and snapshot.values.get("review_decision") == decision.decision
        ):
            return await _persist_terminal(
                db,
                snapshot.values,
                decision.request_id,
                snapshot.values.get("original_query", ""),
            )
        raise HTTPException(status_code=409, detail="review resume is already in progress")
    if record.status != "awaiting_review":
        raise HTTPException(status_code=409, detail="review is not awaiting a decision")

    config = _config(decision.session_id, decision.request_id)
    snapshot = await run_in_threadpool(runtime.graph.get_state, config)
    if (
        not _is_interrupted(snapshot)
        or snapshot.values.get("session_id") != str(decision.session_id)
        or snapshot.values.get("request_id") != str(decision.request_id)
        or snapshot.values.get("review_id") != str(decision.review_id)
    ):
        raise HTTPException(status_code=409, detail="thread is not awaiting this review")

    try:
        await agentic_request_service.claim_resume(
            db,
            request_id=decision.request_id,
            review_id=decision.review_id,
            decision=decision.decision,
            comment=decision.comment,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    try:
        result = await run_in_threadpool(
            _invoke_graph,
            runtime.graph,
            Command(resume={"decision": decision.decision, "comment": decision.comment}),
            config,
            decision.session_id,
            decision.request_id,
            "resume",
        )
    except Exception as exc:
        await agentic_request_service.reset_resume_claim(db, request_id=decision.request_id)
        raise HTTPException(
            status_code=500,
            detail=f"Review resume failed ({type(exc).__name__})",
        ) from exc
    if result.get("__interrupt__"):
        await agentic_request_service.reset_resume_claim(db, request_id=decision.request_id)
        return AgenticChatResponse(
            answer="",
            sources=[],
            session_id=decision.session_id,
            status="awaiting_review",
            request_id=decision.request_id,
            review_id=decision.review_id,
            review_payload=result["__interrupt__"][0].value,
        )
    return await _persist_terminal(
        db,
        result,
        decision.request_id,
        snapshot.values.get("original_query", ""),
    )
