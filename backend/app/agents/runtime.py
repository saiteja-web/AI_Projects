"""PostgreSQL checkpointer lifecycle for the synchronous LangGraph."""

from dataclasses import dataclass
from uuid import UUID

from fastapi.concurrency import run_in_threadpool
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph.state import CompiledStateGraph
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy.engine import make_url

from app.agents.graph import create_graph


@dataclass(slots=True)
class AgenticRuntime:
    pool: ConnectionPool
    checkpointer: PostgresSaver
    graph: CompiledStateGraph


def make_thread_id(session_id: UUID | str, request_id: UUID | str) -> str:
    """Derive an opaque request-scoped thread; clients never provide it."""
    return f"agentic-chat:{session_id}:{request_id}"


def psycopg_conninfo(database_url: str) -> str:
    """Translate SQLAlchemy's asyncpg URL to a Psycopg 3 connection string."""
    return make_url(database_url).set(drivername="postgresql").render_as_string(
        hide_password=False
    )


async def open_agentic_runtime(database_url: str) -> AgenticRuntime:
    """Open the pool and run PostgresSaver.setup exactly once at startup."""
    pool = ConnectionPool(
        conninfo=psycopg_conninfo(database_url),
        kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
        min_size=1,
        max_size=10,
        open=False,
        name="langgraph-checkpointer",
    )
    try:
        await run_in_threadpool(pool.open, True)
        checkpointer = PostgresSaver(pool)
        await run_in_threadpool(checkpointer.setup)
        graph = create_graph(checkpointer=checkpointer)
        return AgenticRuntime(pool, checkpointer, graph)
    except Exception:
        await run_in_threadpool(pool.close)
        raise


async def close_agentic_runtime(runtime: AgenticRuntime | None) -> None:
    if runtime is not None:
        await run_in_threadpool(runtime.pool.close)
