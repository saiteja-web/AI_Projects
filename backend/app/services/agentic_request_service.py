"""Durable idempotency and atomic transcript persistence for graph requests."""

from hashlib import sha256

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.agentic_request import AgenticRequest


async def get_agentic_history(db: AsyncSession, session_id: str) -> list:
    # Lazy import keeps the new request service independently testable and does
    # not change the existing conversation service's dependency surface.
    from app.models.db_models import Message

    result = await db.execute(
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(Message.created_at.asc())
    )
    return list(result.scalars().all())


async def reserve(
    db: AsyncSession, *, request_id, session_id, query: str
) -> tuple[AgenticRequest, bool]:
    query_hash = sha256(query.encode("utf-8")).hexdigest()
    statement = (
        pg_insert(AgenticRequest)
        .values(
            request_id=request_id,
            session_id=session_id,
            query_hash=query_hash,
            status="running",
        )
        .on_conflict_do_nothing(index_elements=[AgenticRequest.request_id])
    )
    result = await db.execute(statement)
    await db.commit()
    lookup = await db.execute(
        select(AgenticRequest).where(AgenticRequest.request_id == request_id)
    )
    record = lookup.scalar_one()
    if record.query_hash != query_hash:
        raise ValueError("request_id is already associated with another query")
    return record, result.rowcount == 1


async def get(db: AsyncSession, *, request_id) -> AgenticRequest | None:
    result = await db.execute(
        select(AgenticRequest).where(AgenticRequest.request_id == request_id)
    )
    return result.scalar_one_or_none()


async def mark_awaiting_review(db: AsyncSession, *, request_id, review_id):
    result = await db.execute(
        select(AgenticRequest)
        .where(AgenticRequest.request_id == request_id)
        .with_for_update()
    )
    record = result.scalar_one()
    if record.status not in {"running", "awaiting_review"}:
        raise ValueError("request is no longer awaiting review")
    if record.review_id is not None and record.review_id != review_id:
        raise ValueError("review ID does not match this request")
    record.status, record.review_id = "awaiting_review", review_id
    await db.commit()
    return record


async def claim_resume(db: AsyncSession, *, request_id, review_id, decision, comment):
    result = await db.execute(
        select(AgenticRequest)
        .where(AgenticRequest.request_id == request_id)
        .with_for_update()
    )
    record = result.scalar_one()
    if record.review_id != review_id:
        raise ValueError("review ID does not match this request")
    if record.status != "awaiting_review":
        raise ValueError("review is not currently awaiting a decision")
    record.status = "resuming"
    record.review_decision = decision
    record.review_comment = comment
    await db.commit()
    return record


async def reset_resume_claim(db: AsyncSession, *, request_id) -> None:
    result = await db.execute(
        select(AgenticRequest)
        .where(AgenticRequest.request_id == request_id)
        .with_for_update()
    )
    record = result.scalar_one_or_none()
    if record is not None and record.status == "resuming":
        record.status = "awaiting_review"
        record.review_decision = None
        record.review_comment = ""
        await db.commit()


async def finish(
    db: AsyncSession,
    *,
    request_id,
    query: str,
    final_status: str,
    answer: str,
    sources: list[dict],
    persist_messages: bool,
) -> AgenticRequest:
    """Atomically save the message pair and idempotency result once."""
    result = await db.execute(
        select(AgenticRequest)
        .where(AgenticRequest.request_id == request_id)
        .with_for_update()
    )
    record = result.scalar_one()
    if record.status in {
        "completed", "review_approved", "review_rejected", "insufficient_evidence"
    }:
        return record
    if persist_messages:
        from app.models.db_models import Message

        user_message = Message(
            session_id=record.session_id,
            role="user",
            content=query,
            sources=[],
        )
        assistant_message = Message(
            session_id=record.session_id,
            role="ai",
            content=answer,
            sources=sources,
        )
        db.add_all([user_message, assistant_message])
        await db.flush()
        record.user_message_id = user_message.id
        record.assistant_message_id = assistant_message.id
    record.status = final_status
    await db.commit()
    await db.refresh(record)
    return record


async def cached_response(db: AsyncSession, record: AgenticRequest) -> tuple[str, list[dict]]:
    if record.assistant_message_id is None:
        return "", []
    from app.models.db_models import Message

    result = await db.execute(
        select(Message).where(Message.id == record.assistant_message_id)
    )
    message = result.scalar_one_or_none()
    return (message.content, message.sources) if message is not None else ("", [])


async def fail(db: AsyncSession, *, request_id) -> None:
    result = await db.execute(
        select(AgenticRequest)
        .where(AgenticRequest.request_id == request_id)
        .with_for_update()
    )
    record = result.scalar_one_or_none()
    if record is not None and record.status == "running":
        record.status = "failed"
        await db.commit()
