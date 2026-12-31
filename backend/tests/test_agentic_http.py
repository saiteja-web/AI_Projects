"""HTTP orchestration idempotency tests with all database/graph calls mocked."""

import logging
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from httpx import ASGITransport, AsyncClient

from app import main
from app.core.database import get_db
from app.models.schemas import ChatRequest, ReviewResumeRequest
from app.routers import agentic_chat


class FakeGraph:
    def __init__(self, initial, resumed=None, snapshot=None):
        self.initial = initial
        self.resumed = resumed
        self.snapshot = snapshot or SimpleNamespace(
            next=("human_review",),
            tasks=[SimpleNamespace(interrupts=[object()])],
            values={},
        )
        self.calls = []

    def invoke(self, value, config):
        self.calls.append((value, config))
        if isinstance(value, dict):
            return self.initial
        return self.resumed

    def get_state(self, config):
        return self.snapshot


def _http_request(graph):
    runtime = SimpleNamespace(graph=graph)
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(agentic_runtime=runtime)))


@pytest.mark.asyncio
async def test_duplicate_agentic_request_returns_cached_response_without_second_persist(monkeypatch):
    session_id, request_id = uuid4(), uuid4()
    record = SimpleNamespace(
        request_id=request_id, session_id=session_id, query="Question?", status="running",
        review_id=None, review_decision=None, answer="", sources=[],
        assistant_message_id=uuid4(),
    )
    calls = {"reserve": 0, "finish": 0}

    async def reserve(*args, **kwargs):
        calls["reserve"] += 1
        return record, calls["reserve"] == 1

    async def finish(db, **kwargs):
        calls["finish"] += 1
        record.status = kwargs["final_status"]
        record.answer = kwargs["answer"]
        record.sources = kwargs["sources"]
        return record

    async def cached_response(db, current):
        return current.answer, current.sources

    monkeypatch.setattr(agentic_chat, "_session_exists", lambda *args: _none())
    monkeypatch.setattr(agentic_chat.agentic_request_service, "reserve", reserve)
    monkeypatch.setattr(agentic_chat.agentic_request_service, "get_agentic_history", lambda *args: _empty())
    monkeypatch.setattr(agentic_chat.agentic_request_service, "finish", finish)
    monkeypatch.setattr(agentic_chat.agentic_request_service, "cached_response", cached_response)
    graph = FakeGraph({
        "execution_status": "completed", "session_id": str(session_id),
        "answer": "Grounded answer", "citations": [{"page": 1, "section": "Policy"}],
    })
    payload = ChatRequest(session_id=session_id, request_id=request_id, query="Question?")

    first = await agentic_chat.agentic_chat(payload, _http_request(graph), object())
    second = await agentic_chat.agentic_chat(payload, _http_request(graph), object())

    assert first == second
    assert first.status == "completed"
    assert calls == {"reserve": 2, "finish": 1}
    assert len(graph.calls) == 1


async def _none():
    return None


async def _empty():
    return []


@pytest.mark.asyncio
async def test_review_resume_is_idempotent_and_conflicting_duplicate_is_rejected(monkeypatch):
    session_id, request_id, review_id = uuid4(), uuid4(), uuid4()
    record = SimpleNamespace(
        request_id=request_id, session_id=session_id, query="Question?",
        status="awaiting_review", review_id=review_id, review_decision=None,
        answer="", sources=[],
        assistant_message_id=uuid4(),
    )
    calls = {"claim": 0, "finish": 0}

    async def get(*args, **kwargs):
        return record

    async def claim(*args, **kwargs):
        calls["claim"] += 1
        record.status = "resuming"
        record.review_decision = kwargs["decision"]
        record.review_comment = kwargs["comment"]

    async def finish(db, **kwargs):
        calls["finish"] += 1
        record.status = kwargs["final_status"]
        record.answer = kwargs["answer"]
        record.sources = kwargs["sources"]
        return record

    async def cached_response(db, current):
        return current.answer, current.sources

    monkeypatch.setattr(agentic_chat, "_session_exists", lambda *args: _none())
    monkeypatch.setattr(agentic_chat.agentic_request_service, "get", get)
    monkeypatch.setattr(agentic_chat.agentic_request_service, "claim_resume", claim)
    monkeypatch.setattr(agentic_chat.agentic_request_service, "finish", finish)
    monkeypatch.setattr(agentic_chat.agentic_request_service, "cached_response", cached_response)
    graph = FakeGraph(
        initial={},
        resumed={
            "execution_status": "completed", "session_id": str(session_id),
            "answer": "Approved answer", "citations": [{"page": 2, "section": "Leave"}],
            "answer_approved": True,
        },
        snapshot=SimpleNamespace(
            next=("human_review",),
            tasks=[SimpleNamespace(interrupts=[object()])],
            values={"session_id": str(session_id), "request_id": str(request_id), "review_id": str(review_id)},
        ),
    )
    request = ReviewResumeRequest(
        session_id=session_id, request_id=request_id, review_id=review_id,
        decision="approve", comment="Looks supported.",
    )

    first = await agentic_chat.resume_review(request, _http_request(graph), object())
    second = await agentic_chat.resume_review(request, _http_request(graph), object())
    assert first.status == second.status == "review_approved"
    assert first.answer == second.answer == "Approved answer"
    assert calls == {"claim": 1, "finish": 1}
    assert len(graph.calls) == 1

    conflicting = request.model_copy(update={"decision": "reject"})
    with pytest.raises(HTTPException) as error:
        await agentic_chat.resume_review(conflicting, _http_request(graph), object())
    assert error.value.status_code == 409


@pytest.mark.asyncio
async def test_get_review_payload_validates_association_and_reads_checkpoint(monkeypatch):
    session_id, request_id, review_id = uuid4(), uuid4(), uuid4()
    record = SimpleNamespace(
        request_id=request_id, session_id=session_id, review_id=review_id,
        status="awaiting_review",
    )
    payload = {
        "review_id": str(review_id), "original_question": "Question?",
        "draft_answer": "Draft", "relevant_evidence": [],
        "citations": [], "reason": "Conflict", "available_decisions": ["approve", "reject"],
    }
    graph = FakeGraph(
        initial={},
        snapshot=SimpleNamespace(
            next=("human_review",),
            tasks=[SimpleNamespace(interrupts=[SimpleNamespace(value=payload)])],
            values={
                "session_id": str(session_id), "request_id": str(request_id),
                "review_id": str(review_id),
            },
        ),
    )
    monkeypatch.setattr(agentic_chat, "_session_exists", lambda *args: _none())
    monkeypatch.setattr(
        agentic_chat.agentic_request_service, "get", lambda *args, **kwargs: _record(record)
    )
    response = await agentic_chat.get_review_payload(
        review_id, _http_request(graph), object(), session_id, request_id
    )
    assert response.status == "awaiting_review"
    assert response.review_payload == payload


async def _record(value):
    return value


@pytest.mark.asyncio
async def test_graph_exception_is_logged_before_generic_500_and_marks_request_failed(monkeypatch, caplog):
    session_id, request_id = uuid4(), uuid4()
    record = SimpleNamespace(request_id=request_id, session_id=session_id, status="running")

    class RaisingGraph:
        def invoke(self, _value, _config):
            raise RuntimeError("synthetic graph failure")

    async def reserve(*_args, **_kwargs):
        return record, True

    async def fail(_db, *, request_id):
        assert request_id == record.request_id
        record.status = "failed"

    monkeypatch.setattr(agentic_chat, "_session_exists", lambda *_args: _none())
    monkeypatch.setattr(agentic_chat.agentic_request_service, "reserve", reserve)
    monkeypatch.setattr(
        agentic_chat.agentic_request_service, "get_agentic_history", lambda *_args: _empty()
    )
    monkeypatch.setattr(agentic_chat.agentic_request_service, "fail", fail)

    with caplog.at_level(logging.ERROR, logger=agentic_chat.__name__):
        with pytest.raises(HTTPException) as error:
            await agentic_chat.agentic_chat(
                ChatRequest(session_id=session_id, request_id=request_id, query="Question?"),
                _http_request(RaisingGraph()),
                object(),
            )

    assert error.value.status_code == 500
    assert "RuntimeError" in error.value.detail
    assert record.status == "failed"
    assert "stage=graph_execution" in caplog.text
    assert "RuntimeError: synthetic graph failure" in caplog.text


@pytest.mark.asyncio
async def test_terminal_failures_log_stage_without_exposing_document_text(monkeypatch, caplog):
    session_id, request_id = uuid4(), uuid4()
    failed = []

    async def mark_failed(_db, *, request_id):
        failed.append(request_id)

    monkeypatch.setattr(agentic_chat.agentic_request_service, "fail", mark_failed)
    result = {
        "session_id": str(session_id),
        "execution_status": "grading_failed",
        "termination_reason": "grading_failed",
        "grading_error": "ClientError",
    }

    with caplog.at_level(logging.ERROR, logger=agentic_chat.__name__):
        response = await agentic_chat._persist_terminal(
            object(), result, request_id, "private document question"
        )

    assert response.status == "failed"
    assert failed == [request_id]
    assert f"request_id={request_id}" in caplog.text
    assert "execution_status=grading_failed" in caplog.text
    assert "stage_error=ClientError" in caplog.text
    assert "private document question" not in caplog.text


def test_review_payload_rejects_invalid_decision_and_client_thread_id():
    common = {"session_id": uuid4(), "request_id": uuid4(), "review_id": uuid4()}
    with pytest.raises(ValidationError):
        ReviewResumeRequest(**common, decision="maybe")
    with pytest.raises(ValidationError):
        ReviewResumeRequest(**common, decision="approve", thread_id="some-other-thread")


@pytest.mark.asyncio
async def test_agentic_chat_http_route_returns_additive_response_schema(monkeypatch):
    session_id, request_id = uuid4(), uuid4()
    record = SimpleNamespace(
        request_id=request_id, session_id=session_id, status="running",
        review_id=None, review_decision=None, assistant_message_id=uuid4(),
    )
    graph = FakeGraph({
        "execution_status": "completed", "session_id": str(session_id),
        "answer": "Grounded answer", "citations": [{"page": 3, "section": "Policy"}],
    })

    async def db_dependency():
        yield object()

    async def reserve(*args, **kwargs):
        return record, True

    async def no_messages(*args, **kwargs):
        return []

    async def finish(db, **kwargs):
        record.status = kwargs["final_status"]
        return record

    async def cached(db, current):
        return "Grounded answer", [{"page": 3, "section": "Policy"}]

    monkeypatch.setattr(agentic_chat, "_session_exists", lambda *args: _none())
    monkeypatch.setattr(agentic_chat.agentic_request_service, "reserve", reserve)
    monkeypatch.setattr(agentic_chat.agentic_request_service, "get_agentic_history", no_messages)
    monkeypatch.setattr(agentic_chat.agentic_request_service, "finish", finish)
    monkeypatch.setattr(agentic_chat.agentic_request_service, "cached_response", cached)
    monkeypatch.setattr(main.app.state, "agentic_runtime", SimpleNamespace(graph=graph), raising=False)
    main.app.dependency_overrides[get_db] = db_dependency
    try:
        async with AsyncClient(
            transport=ASGITransport(app=main.app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/agentic-chat",
                json={
                    "session_id": str(session_id),
                    "request_id": str(request_id),
                    "query": "Question?",
                },
            )
    finally:
        main.app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["request_id"] == str(request_id)
    assert response.json()["sources"] == [{"page": 3, "section": "Policy"}]
