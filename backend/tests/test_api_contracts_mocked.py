"""HTTP contract tests for existing routes without a PostgreSQL dependency."""

from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from app import main
from app.core.database import get_db
from app.services import db_service


class _Scalars:
    def first(self):
        return SimpleNamespace(id=SESSION_ID)


class _Result:
    def scalars(self):
        return _Scalars()


class _FakeDB:
    async def execute(self, _statement):
        return _Result()


SESSION_ID = uuid4()


@pytest.fixture
def fake_database(monkeypatch):
    db = _FakeDB()

    async def dependency():
        yield db

    main.app.dependency_overrides[get_db] = dependency
    monkeypatch.setattr(db_service, "save_message", lambda *args, **kwargs: _done())
    yield db
    main.app.dependency_overrides.clear()


async def _done():
    return None


@pytest.mark.asyncio
async def test_health_and_model_endpoints_remain_available(fake_database):
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
        health = await client.get("/health")
        models = await client.get("/models/")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert models.status_code == 200
    assert models.json()["models"]


@pytest.mark.asyncio
async def test_legacy_chat_response_contract_is_unchanged(fake_database, monkeypatch):
    monkeypatch.setattr(
        "app.routers.chat.rag_service.query_rag",
        lambda *args: {
            "answer": "A supported answer.",
            "sources": [{"page": 1, "section": "Policy"}],
        },
    )
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
        response = await client.post(
            "/api/chat", json={"session_id": str(SESSION_ID), "query": "Question?"}
        )
    assert response.status_code == 200
    assert response.json() == {
        "answer": "A supported answer.",
        "sources": [{"page": 1, "section": "Policy"}],
        "session_id": str(SESSION_ID),
    }


@pytest.mark.asyncio
async def test_history_endpoint_returns_existing_message_contract(fake_database, monkeypatch):
    message = SimpleNamespace(
        id=uuid4(), role="ai", content="A supported answer.",
        sources=[{"page": 2, "section": "Leave"}],
        created_at=datetime.now(timezone.utc),
    )
    async def history(*args):
        return [message]

    monkeypatch.setattr(db_service, "get_history", history)
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
        response = await client.get(f"/api/history/{SESSION_ID}")
    assert response.status_code == 200
    assert response.json()["session_id"] == str(SESSION_ID)
    assert response.json()["messages"][0]["sources"] == [{"page": 2, "section": "Leave"}]


@pytest.mark.asyncio
async def test_upload_endpoint_still_validates_and_returns_legacy_shape(fake_database, monkeypatch):
    async def create_session(*args):
        return SimpleNamespace(id=SESSION_ID)

    monkeypatch.setattr(db_service, "create_session", create_session)
    monkeypatch.setattr("app.routers.upload.rag_service.save_uploaded_pdf", lambda *args: "/tmp/fake.pdf")
    monkeypatch.setattr("app.routers.upload.rag_service.build_rag_index", lambda *args: None)
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
        invalid = await client.post("/api/upload", files={"file": ("notes.txt", b"no", "text/plain")})
        valid = await client.post("/api/upload", files={"file": ("policy.pdf", b"%PDF-fake", "application/pdf")})
    assert invalid.status_code == 400
    assert valid.status_code == 200
    assert valid.json() == {
        "session_id": str(SESSION_ID), "filename": "policy.pdf", "status": "ready"
    }
