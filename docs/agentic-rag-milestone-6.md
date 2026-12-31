# Milestone 6: Checkpointing and local review

## Runtime and threads

The graph remains synchronous. FastAPI runs `invoke()` and `get_state()` in its
thread pool, while SQLAlchemy continues to use its existing asyncpg engine.
FastAPI lifespan creates a separate Psycopg 3 `ConnectionPool` from the existing
database URL, configures `PostgresSaver` with autocommit and `dict_row`, and runs
the checkpointer's documented `setup()` once at startup. Shutdown closes the
Psycopg pool and the SQLAlchemy engine. LlamaIndex retains its existing Psycopg
2 driver; the two drivers use separate pools against the same PostgreSQL server.

Every agentic execution gets a request ID. LangGraph's thread ID is derived on
the server as `agentic-chat:{session_id}:{request_id}`. A session remains the
conversation identity, while each request gets isolated checkpoint state. The
resume endpoint accepts session/request/review IDs, verifies all three against
the request mapping and checkpoint snapshot, then derives the same thread ID.
There is no client supplied `thread_id` field.

## Review and interrupt replay

Only evidence conflict currently triggers review: relevance conflict creates a
draft from the usable evidence and routes to review; grounding conflict routes
the existing draft to review. Ordinary verified answers do not interrupt.
The review node payload contains the deterministic review ID, question, draft,
evidence, validated citations, reason, and approve/reject choices.

LangGraph resumes the interrupted node from its beginning. `prepare_review`
writes the deterministic review ID and reason before the interrupt; the review
node reconstructs its payload from checkpoint state and performs no database
writes before `interrupt()`. After `Command(resume=...)`, the same interrupt call
returns the validated Pydantic decision. Approval keeps the draft/citations and
marks `answer_approved`; rejection clears the draft/citations and yields an
explicit clarification response.

## Persistence and idempotency

The existing `sessions` and `messages` remain canonical conversation storage.
Checkpoint tables hold graph snapshots only. Raw retrieved chunks are cleared
after grading; the synthesis evidence remains until grounding/review finishes,
then terminal nodes clear it from the final checkpoint. Chat history sent into
the graph is limited to the latest 12 messages.

Exactly-once transcript persistence needs an association that the current
`messages` table does not have: it has no request ID. The new, small
`agentic_requests` table stores the request ID, session ID, query hash, review
status/decision, and IDs of the two canonical message rows. It does not copy
answer or document text. The two message inserts and final request status update
run in one transaction, so a retry after completion returns the existing
assistant message instead of inserting another pair. A row lock claims resume
before graph invocation; repeat decisions after completion return the cached
message, and a different decision gets HTTP 409.

`Base.metadata.create_all()` creates this new table on a database where it is
missing; it does not alter existing tables. A production deployment should use
an explicit migration for the new table. No existing table was changed.

## HTTP endpoints

- Existing `/api/chat` and its response schema remain unchanged.
- `POST /api/agentic-chat` runs the checkpointed graph and returns the additive
  Agentic response with `status`, request ID, and review payload when paused.
- `GET /api/review/{review_id}?session_id=...&request_id=...` reads the pending
  interrupt payload from the checkpoint.
- `POST /api/review/resume` accepts approve/reject and an optional comment.

This review endpoint is a local development demonstration. The app has no
reviewer authentication, so it does not establish production reviewer
authorization.

## Tracing

When `LANGSMITH_TRACING=true` and an API key is configured, the OpenTelemetry
exporter carries graph execution and per-node spans to LangSmith. Spans include
request/session IDs, node names, attempt counts, and safe routing statuses.
They do not attach prompts, retrieved text, or API keys. Start and resume are
separate graph execution spans correlated by request ID; LangSmith does not
represent an interrupt/resume as one continuously open span.

## Environment limitation

No PostgreSQL server or Docker daemon was available for a real checkpointer or
database integration test in this environment.
