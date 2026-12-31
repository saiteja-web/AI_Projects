"""Pydantic schemas = API request/response shapes (DTOs).

Per the project structure, these live here alongside the SQLAlchemy models.
Think of them as TypeScript interfaces / Java DTOs — they validate and
shape the JSON that crosses the API boundary.
"""
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


# ── History endpoint responses ────────────────────────────────
class MessageOut(BaseModel):
    """One message as returned by GET /api/history/{session_id}."""

    id: UUID
    role: str
    content: str
    sources: list[dict]
    created_at: datetime

    # Allow building from SQLAlchemy objects directly (ORM mode)
    model_config = {"from_attributes": True}


class HistoryOut(BaseModel):
    """Full history response: a session id and its messages."""

    session_id: UUID
    messages: list[MessageOut]


# ── Upload endpoint response (used in Phase 2) ────────────────
class UploadResponse(BaseModel):
    session_id: UUID
    filename: str
    status: str


# ── Chat endpoint request/response (used in Phase 3) ──────────
class ChatRequest(BaseModel):
    session_id: UUID
    query: str = Field(min_length=1)  # empty string → 422
    model_id: str | None = None  # Model identifier
    # Optional idempotency key. The server derives the thread ID from this and
    # the session; clients never submit a raw LangGraph thread ID.
    request_id: UUID | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    session_id: UUID


class AgenticChatResponse(ChatResponse):
    status: Literal[
        "completed",
        "awaiting_review",
        "review_approved",
        "review_rejected",
        "insufficient_evidence",
        "failed",
    ] = "completed"
    request_id: UUID | None = None
    review_id: UUID | None = None
    review_payload: dict | None = None


class ReviewResumeRequest(BaseModel):
    """Local development review decision; not reviewer authentication."""

    model_config = {"extra": "forbid"}

    session_id: UUID
    request_id: UUID
    review_id: UUID
    decision: Literal["approve", "reject"]
    comment: str = Field(default="", max_length=2000)
