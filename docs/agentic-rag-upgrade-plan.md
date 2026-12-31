# Agentic RAG Architecture (Implemented)

This document describes the current implementation. The original staged upgrade
proposal has been replaced by the shipped boundaries and behavior.

## Request path

The legacy `POST /api/chat` remains a direct `rag_service.query_rag()` call with
its original request/response contract. The additive `POST /api/agentic-chat`
uses a request-scoped LangGraph execution. Both read/write the existing
`sessions` and `messages` transcript schema. The agentic route loads at most the
latest 12 persisted messages as query-understanding context and delays transcript
message persistence until a terminal graph result.

```mermaid
flowchart TD
  A[POST /api/agentic-chat] --> B[Validate session and reserve request ID]
  B --> C[Load recent session messages]
  C --> D[understand_query]
  D --> E[retrieve_documents via LlamaIndex]
  E --> F[grade_evidence with structured Gemini output]
  F -->|sufficient| G[generate_answer via rag_service]
  F -->|insufficient, attempts remain| H[rewrite_query]
  H --> E
  F -->|attempt 3 insufficient| I[Explicit insufficient response]
  F -->|conflicting| J[Generate a conflict draft]
  G --> K[Deterministic citation validation]
  K --> L[verify_grounding with structured Gemini output]
  L -->|verified| M[Completed terminal]
  L -->|recoverable unsupported answer and attempts remain| H
  L -->|conflicting| N[prepare_review]
  J --> N
  N --> O[human_review: interrupt]
  O -->|approve| P[Approved terminal]
  O -->|reject| Q[Rejected terminal]
  M --> R[Atomic request status and transcript persistence]
  P --> R
  Q --> R
  I --> R
```

## Service responsibilities

- `node_parser.py` uses pypdf layout-aware extraction, heading-based sections,
  sentence grouping, and page/section metadata. No changes were made to the
  ingestion strategy for the graph integration.
- `embeddings.py` retains `BAAI/bge-small-en-v1.5` through fastembed.
- `rag_service.py` owns LlamaIndex configuration, Gemini-backed synthesis,
  session-filtered retrieval, and PostgreSQL/pgvector storage. The graph calls
  its `retrieve_documents()` and `generate_answer()` operations; legacy
  `query_rag()` still composes both.
- `nodes.py` owns query understanding, retrieval, collective relevance grading,
  query rewriting, grounded answer generation, deterministic citation checks,
  grounding evaluation, and review preparation/decision handling.
- `graph.py` owns `StateGraph` node registration and conditional routing. One
  application counter caps retrieval at three total attempts across relevance
  insufficiency and recoverable grounding failures.
- `runtime.py` owns the synchronous `PostgresSaver` pool lifecycle and derives
  request thread IDs from server-known session/request IDs.
- `agentic_chat.py` exposes additive start, review-payload, and resume APIs.
  The existing chat endpoint is not routed through the new graph, so current
  frontend behavior stays unchanged until a later UI integration.

## Evidence and citations

The relevance grader evaluates each retrieval chunk against the standalone
query and makes a collective sufficient/insufficient/conflicting assessment.
Only relevant and partially relevant chunks reach synthesis. The answer node
records the exact `MetadataMode.LLM` content sent through LlamaIndex. Grounding
verification separately evaluates answer claims against those exact chunks.
It returns supported/unsupported/contradictory claims and missing information
with a structured verdict. Invalid model output cannot authorize completion.

The public citation schema remains `{page, section}`. Citation validation checks
every pair against metadata on the exact synthesis evidence and removes
duplicates before it can be returned. The grounding model is not responsible
for citation validation.

## Retry and review policy

The initial retrieval counts as attempt one. An insufficient relevance result
or a recoverable partial/unsupported grounding result can pass through
`rewrite_query` and the same retrieval/grading nodes while attempts remain. The
LLM does not control the attempt count. No answer is regenerated from identical
evidence after a grounding failure; a rewrite and a new retrieval precede it.

Evidence conflict creates a draft and interrupts for review. A grounding
conflict interrupts with its generated draft. Verified answers do not interrupt.
Approval marks the result as reviewer-approved, retaining validated citations;
rejection clears the draft and returns a clarification response. This is a
local demonstration, not an authenticated reviewer workflow.

`human_review` constructs the same payload on each execution and calls
`interrupt()` without performing database writes. LangGraph resumes the node
from its beginning; the deterministic review ID and payload source are already
in checkpoint state. The node validates the `Command(resume=...)` value with
Pydantic before it can route to approval or rejection.

## Persistence and thread safety

FastAPI lifespan opens the Psycopg 3 pool, calls the supported checkpointer
`setup()` once, compiles the graph with `PostgresSaver`, then closes the pool on
shutdown. The existing Psycopg 2 dependency for LlamaIndex and the asyncpg
SQLAlchemy pool for app data are retained.

Each request uses `agentic-chat:{session_id}:{request_id}` as its LangGraph
thread ID. This prevents concurrent requests in one conversation from sharing
checkpoint state. Resume derives the same ID from the request association and
checks checkpoint session/request/review values plus the pending interrupt.
Clients cannot submit raw thread IDs.

The additional `agentic_requests` table is a small request/idempotency ledger:
request ID, session ID, query hash, review state, and IDs of canonical transcript
messages. It avoids copying answer or source content and supports atomic
message-pair plus terminal-status persistence. Repeated completed requests
return the existing assistant message. Repeated identical review decisions
return the completed response; a conflicting decision receives HTTP 409.

The new table is additive and `create_all()` can create it when missing, but
`create_all()` is not a migration tool. Deployments should migrate it explicitly
before enabling the agentic endpoint. LangGraph checkpointer tables are created
by `PostgresSaver.setup()`.

## Observability

With LangSmith tracing enabled, OpenTelemetry spans cover graph executions and
individual graph nodes, including request/session IDs, attempt counts, node
names, and safe routing statuses. No prompt or document content is attached as
span attributes. Start and resume are separate spans correlated by request ID;
an interrupt does not hold a single trace span open across the HTTP pause.

## Known boundaries

- Existing `/api/chat` remains the stable legacy path. The additive agentic route
  is available but the frontend has no review interface.
- Review endpoints have no user authentication and must remain a local
  development demonstration until reviewer identity and authorization exist.
- Real PostgreSQL checkpoint persistence/restart behavior and live LangSmith
  export were not verified in the current environment because Docker and local
  PostgreSQL were unavailable.
- Full database-backed API tests need PostgreSQL. Mocked API contract tests and
  graph/checkpoint semantics are separate from those real integration checks.
