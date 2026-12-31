"""FastAPI lifespan tests with PostgreSQL startup services mocked."""

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from app import main


@pytest.mark.asyncio
async def test_lifespan_initializes_tracing_tables_and_graph_then_closes(monkeypatch):
    events = []

    class FakeConnection:
        async def run_sync(self, callback):
            events.append(("create_all", callback.__name__))

    class FakeEngine:
        @asynccontextmanager
        async def begin(self):
            events.append(("begin",))
            yield FakeConnection()

        async def dispose(self):
            events.append(("engine_dispose",))

    runtime = object()
    monkeypatch.setattr(main, "engine", FakeEngine())
    monkeypatch.setattr(main, "setup_tracing", lambda: events.append(("tracing",)))

    async def open_runtime(database_url):
        events.append(("runtime_open", database_url))
        return runtime

    async def close_runtime(value):
        events.append(("runtime_close", value))

    monkeypatch.setattr(main, "open_agentic_runtime", open_runtime)
    monkeypatch.setattr(main, "close_agentic_runtime", close_runtime)
    app = SimpleNamespace(state=SimpleNamespace())

    async with main.lifespan(app):
        assert app.state.agentic_runtime is runtime
        assert events[:3] == [
            ("tracing",),
            ("begin",),
            ("create_all", "create_all"),
        ]

    assert events[-2:] == [("runtime_close", runtime), ("engine_dispose",)]


def test_existing_and_agentic_routers_are_registered():
    paths = {route.path for route in main.app.routes}
    assert {
        "/api/upload",
        "/api/chat",
        "/api/history/{session_id}",
        "/models/",
        "/health",
        "/api/agentic-chat",
        "/api/review/{review_id}",
        "/api/review/resume",
    } <= paths
