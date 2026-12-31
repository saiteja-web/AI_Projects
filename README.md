# Document Chat with Agentic RAG

An intelligent document-question-answering platform upgraded from a traditional Retrieval-Augmented Generation (RAG) application into a state-driven Agentic RAG workflow.

The application allows users to upload PDF documents and ask questions grounded in their contents. It combines **LlamaIndex for RAG operations**, **LangGraph for workflow orchestration**, **Google Gemini for language-model operations**, and **PostgreSQL with pgvector for persistent vector storage**.

The upgraded architecture introduces evidence evaluation, adaptive query rewriting, bounded retrieval retries, answer-grounding verification, persistent workflow checkpoints, and Human-in-the-Loop (HITL) review.

This repository is also intended to demonstrate practical implementation of Agentic AI concepts, including graph-based orchestration, structured LLM outputs, state management, conditional routing, checkpointing, and workflow recovery.

---

# 1. Project Overview

## 1.1 Problem with traditional RAG

A traditional RAG pipeline generally follows this sequence:

1. Receive a user question.
2. Convert the question into an embedding.
3. Retrieve relevant document chunks.
4. Pass retrieved chunks and the question to an LLM.
5. Generate an answer.

Although this approach works for many document-question-answering tasks, it has limitations:

- Retrieved chunks may not contain sufficient information.
- Similarity retrieval does not guarantee semantic relevance.
- The LLM may generate unsupported claims.
- The retrieved documents may contain contradictory information.
- A poorly formulated question may produce poor retrieval results.
- There is no explicit mechanism to recover from insufficient evidence.
- The system does not inherently provide a controlled human-review workflow.

The upgraded application addresses these limitations by introducing an orchestration layer that evaluates the intermediate results and determines what should happen next.

## 1.2 What the upgraded application does

The application supports:

- PDF upload and document processing.
- Section-aware text chunking.
- Embedding generation using BGE-small through FastEmbed.
- Vector storage using PostgreSQL and pgvector.
- Semantic document retrieval through LlamaIndex.
- Query understanding using Gemini.
- Evidence relevance and conflict evaluation.
- Query rewriting when evidence is insufficient.
- Bounded retrieval retries.
- Answer synthesis using LlamaIndex.
- Deterministic citation validation.
- Grounding verification using Gemini.
- Human review when conflicting evidence is detected.
- PostgreSQL-backed LangGraph checkpointing.
- Resumption of interrupted workflows.
- Canonical conversation-history persistence.
- A React-based conversational interface.

## 1.3 Traditional RAG versus Agentic RAG

| Capability | Traditional RAG | Agentic RAG |
|---|---|---|
| Query processing | Direct query processing | Query understanding and transformation |
| Retrieval | Usually one retrieval pass | Conditional and repeated retrieval |
| Evidence evaluation | Often implicit | Explicit relevance evaluation |
| Query rewriting | Usually absent | Conditional query rewriting |
| Retry mechanism | Usually absent | Bounded retrieval attempts |
| Answer generation | LLM synthesis | Synthesis after evidence evaluation |
| Grounding verification | Often absent | Separate grounding evaluation |
| Conflict handling | Often leaves conflict to the LLM | Explicit human-review path |
| Workflow persistence | Application-dependent | LangGraph checkpointing |
| Execution control | Mostly linear | State-driven conditional transitions |

The important difference is that the upgraded application does not blindly continue from retrieval to answer generation. It evaluates intermediate results and makes workflow decisions.

---

# 2. Technology Stack and Responsibilities

| Technology | Responsibility |
|---|---|
| Python | Backend implementation |
| FastAPI | HTTP API and request handling |
| LlamaIndex | Document indexing, retrieval and answer synthesis |
| LangGraph | Workflow orchestration and state transitions |
| Google Gemini | Query understanding, evidence evaluation, rewriting and grounding evaluation |
| FastEmbed | Local embedding generation |
| BGE-small | Text embedding model |
| PostgreSQL | Application and persistent data storage |
| pgvector | Vector similarity search |
| HNSW | Approximate nearest-neighbour vector indexing |
| SQLAlchemy | Application database models and asynchronous database access |
| asyncpg | Asynchronous PostgreSQL driver |
| Psycopg 2 | PostgreSQL integration used by LlamaIndex's pgvector adapter |
| Psycopg 3 | PostgreSQL integration for LangGraph checkpointing |
| psycopg-pool | Connection pooling for the graph checkpointer |
| Pydantic | Request validation and structured LLM output validation |
| React | Frontend user interface |
| TypeScript | Frontend type safety |
| Jest | Frontend unit testing |
| React Testing Library | Frontend component testing |
| OpenTelemetry | Tracing instrumentation |
| LangSmith | Optional LangGraph/LangChain ecosystem tracing |

## 2.1 Why LlamaIndex and LangGraph are used together

They solve different problems.

**LlamaIndex is responsible for RAG operations:**

- Document processing.
- Indexing.
- Embedding integration.
- Vector retrieval.
- Context preparation.
- Answer synthesis.

**LangGraph is responsible for orchestration:**

- Defining workflow nodes.
- Maintaining shared state.
- Controlling execution order.
- Making conditional routing decisions.
- Repeating retrieval when necessary.
- Managing workflow completion and failure.
- Persisting execution checkpoints.
- Interrupting and resuming workflows.

The existing LlamaIndex implementation is retained instead of replacing it with another RAG framework.

LangGraph acts as an orchestration layer around the existing RAG services.

This separation avoids coupling document retrieval and synthesis directly to workflow-control logic.

---

# 3. High-Level System Architecture

The application has five main logical layers.

```mermaid
flowchart TB
    User["User"]

    subgraph Frontend["Frontend Layer"]
        UI["React Chat Interface"]
        Upload["PDF Upload"]
        ReviewUI["Human Review Interface"]
        Execution["Agent Execution Panel"]
    end

    subgraph Backend["FastAPI Application Layer"]
        UploadAPI["Upload API"]
        ChatAPI["Legacy Chat API"]
        AgentAPI["Agentic Chat API"]
        ReviewAPI["Review API"]
        HistoryAPI["History API"]
    end

    subgraph RAG["LlamaIndex RAG Layer"]
        Parser["PDF Parser"]
        Chunker["Section-aware Chunker"]
        Embedding["FastEmbed BGE-small"]
        Retrieval["Document Retrieval"]
        Synthesis["Answer Synthesis"]
    end

    subgraph Orchestration["LangGraph Orchestration Layer"]
        Understand["Query Understanding"]
        Grade["Evidence Grading"]
        Rewrite["Query Rewriting"]
        Ground["Grounding Evaluation"]
        HITL["Human Review Interrupt"]
    end

    subgraph Database["Persistence Layer"]
        PG[("PostgreSQL + pgvector")]
        AppDB[("Application Tables")]
        Checkpoint[("LangGraph Checkpoints")]
    end

    User --> UI
    UI --> UploadAPI
    UI --> ChatAPI
    UI --> AgentAPI
    UI --> ReviewAPI

    UploadAPI --> Parser
    Parser --> Chunker
    Chunker --> Embedding
    Embedding --> PG

    ChatAPI --> Retrieval
    AgentAPI --> Understand
    Understand --> Retrieval

    Retrieval <--> PG
    Retrieval --> Grade
    Grade --> Rewrite
    Rewrite --> Retrieval
    Grade --> Synthesis
    Synthesis --> Ground
    Ground --> HITL

    AgentAPI --> AppDB
    HistoryAPI --> AppDB
    HITL --> Checkpoint
    ReviewAPI --> Checkpoint

    HITL --> ReviewUI
    Execution --> UI
```

The diagram represents logical responsibilities rather than every internal function call.

---

# 4. Document Ingestion and Indexing Architecture

Before a document can be queried, it must be processed and indexed.

The ingestion pipeline is separate from the Agentic RAG query workflow.

```mermaid
flowchart TD
    A["PDF Upload"] --> B["PDF Text Extraction"]
    B --> C["Section and Metadata Extraction"]
    C --> D["Section-aware Chunking"]
    D --> E["Embedding Generation"]
    E --> F["PostgreSQL + pgvector"]
    F --> G["HNSW Index"]
```

## 4.1 PDF parsing

The application uses `pypdf` to extract text from uploaded PDF documents.

The parser extracts document text and preserves useful information such as:

- Page number.
- Section information.
- Document metadata.

Page and section metadata are important because the application uses them to construct citations.

## 4.2 Section-aware chunking

The extracted document text is split into smaller chunks.

Instead of treating the entire document as one large string, the chunking process considers document structure and sentence boundaries.

Why chunking is required:

- LLM context windows are limited.
- Retrieving a complete document for every question is inefficient.
- Smaller chunks improve retrieval precision.
- Metadata allows retrieved chunks to be traced to their original locations.

Each chunk is associated with metadata such as its source page and section.

## 4.3 Embedding generation

The application uses the BGE-small embedding model through FastEmbed.

An embedding converts text into a numerical vector.

Conceptually:

```text
Text:
"Employees are entitled to annual leave."

             |
             v

Embedding Model

             |
             v

Vector:
[0.12, -0.34, 0.56, ...]
```

The configured embedding dimension is 384.

The same embedding model must be used consistently for document indexing and query embedding.

## 4.4 Vector storage

PostgreSQL with the pgvector extension stores the embeddings.

The configured HNSW index supports approximate nearest-neighbour vector retrieval.

HNSW helps retrieve similar vectors efficiently without requiring an exhaustive comparison against every stored vector.

The LlamaIndex pgvector adapter uses Psycopg 2 integration.

---

# 5. Agent Architecture

## 5.1 Architectural approach

The upgraded application uses a **single orchestrated LangGraph workflow containing specialized processing nodes**.

It is important to distinguish this from a distributed multi-agent architecture.

The workflow does not require independently deployed agents communicating through message brokers or separate agent services.

Instead:

- LangGraph coordinates execution.
- Each node owns a particular processing responsibility.
- Nodes communicate through shared graph state.
- Conditional edges decide which node executes next.
- LLM-powered nodes handle reasoning and language tasks.
- Deterministic nodes handle validation and application-level operations.

Some nodes invoke LLMs, while others invoke existing services or perform deterministic processing.

The word "agent" describes the broader Agentic RAG capability of the application; individual graph nodes should not automatically be considered independent autonomous agents.

## 5.2 Agentic workflow

```mermaid
flowchart TD
    START(["START"])
    A["Understand Query"]
    B["Retrieve Documents"]
    C["Grade Evidence"]

    D["Rewrite Query"]
    E["Generate Answer"]
    F["Validate Citations"]
    G["Verify Grounding"]

    H["Generate Conflict Draft"]
    I["Prepare Review"]
    J["Human Review Interrupt"]

    K["Completed"]
    L["Insufficient Evidence"]
    M["Review Approved"]
    N["Review Rejected"]
    X["Terminal Failure"]

    START --> A
    A --> B
    B --> C

    C -->|"Sufficient"| E
    C -->|"Insufficient, attempts remain"| D
    C -->|"Insufficient, limit reached"| L
    C -->|"Conflicting"| H
    C -->|"Grading failure"| X

    D --> B

    E --> F
    F --> G

    G -->|"Verified"| K
    G -->|"Recoverable gap"| D
    G -->|"Conflicting"| H
    G -->|"Evaluation failure"| X

    H --> I
    I --> J

    J -->|"Approve"| M
    J -->|"Reject"| N
```

This diagram represents the logical workflow. The actual Python graph definition is authoritative for exact node names, routing labels, and terminal nodes.

## 5.3 Node responsibilities

### Node 1: Query Understanding

**Purpose:** Understand the user's current question in the context of the conversation.

A user may ask:

```text
User: What is the leave policy?

User: What about for employees who joined recently?
```

The second question depends on the previous conversation.

The query-understanding stage uses conversation context to create a standalone question that can be used for retrieval.

Conceptual transformation:

```text
Original query:
"What about for employees who joined recently?"

Standalone query:
"What is the leave policy for recently joined employees?"
```

Why this is necessary:

- Vector retrieval should receive a meaningful query.
- Follow-up questions may omit important entities.
- Conversation context helps resolve references.
- The retrieval pipeline should not depend on ambiguous conversational phrasing.

**Input:** Original query and relevant conversation history.

**Processing:** Gemini-based query understanding.

**Output:** Standalone retrieval query and associated state updates.

### Node 2: Document Retrieval

**Purpose:** Retrieve candidate evidence from the document index.

This node delegates retrieval to the existing LlamaIndex service.

The retrieval process:

1. Takes the current retrieval query.
2. Generates a query embedding using the configured embedding model.
3. Searches the PostgreSQL vector index.
4. Retrieves relevant document chunks.
5. Preserves source metadata.
6. Updates the graph state with the retrieved evidence.

The retrieval node also participates in enforcing the application's bounded retrieval-attempt policy.

**Input:** Current retrieval query and retrieval configuration.

**Output:** Retrieved chunks, metadata, and updated retrieval-attempt information.

The retrieval node does not independently decide whether the retrieved evidence is sufficient. That responsibility belongs to evidence grading.

### Node 3: Evidence Grading

**Purpose:** Evaluate whether retrieved chunks contain useful evidence for answering the question.

Retrieval similarity does not guarantee that a chunk actually answers the user's question.

For example:

```text
Question:
What is the annual leave allowance?

Retrieved chunk:
The company provides medical insurance and
transportation benefits.
```

The chunk may be semantically related to employee benefits, but it does not answer the question.

The grading stage evaluates retrieved evidence using structured Gemini output.

Conceptually, evidence can be classified into:

- Relevant.
- Partially relevant.
- Irrelevant.
- Conflicting.

The application also determines the overall evidence assessment.

The workflow uses three important overall outcomes:

| Outcome | Meaning |
|---|---|
| Sufficient | Evidence is adequate for answer generation |
| Insufficient | Evidence does not adequately answer the question |
| Conflicting | Evidence contains contradictory information requiring review |

The application validates the structured response rather than blindly trusting the LLM output.

Validation includes:

- Checking that returned chunk identifiers belong to the retrieved evidence.
- Validating classifications.
- Validating evidence groups.
- Checking that a conflict assessment has sufficient supporting evidence.
- Rejecting invalid structured output.

**Input:** User query and retrieved chunks.

**Output:** Evidence classifications, overall assessment, missing information, and conflict information where applicable.

**Routing:**

```text
Sufficient   -> Answer Generation

Insufficient -> Query Rewrite, if attempts remain

Conflicting  -> Conflict Review

Invalid      -> Grading Failure
```

### Node 4: Query Rewriting

**Purpose:** Improve the retrieval query when the available evidence is insufficient.

The rewrite node should not simply repeat the original question.

It considers information such as:

- Original user question.
- Standalone query.
- Previous retrieval query.
- Evidence assessment.
- Missing information.
- Previous retrieval-attempt summary.

The rewrite stage generates a new query intended to retrieve evidence that was not found previously.

Example:

```text
Original query:
"What is the employee leave policy?"

First retrieval:
Only general employee benefits were retrieved.

Missing information:
Annual leave entitlement.

Rewritten query:
"What is the annual leave entitlement for employees?"
```

The rewritten query is then passed back to document retrieval.

The rewrite stage uses structured output and application validation to reject invalid or empty rewrites.

The rewrite prompt is designed to use compact evidence summaries rather than sending full retrieved document contents unnecessarily.

**Input:** Previous query, grading result, and retrieval-attempt information.

**Output:** Improved retrieval query.

### Node 5: Answer Generation

**Purpose:** Generate a response using evidence that passed the relevance-evaluation stage.

The application delegates answer synthesis to LlamaIndex.

The generation stage should use only the evidence selected for synthesis, rather than every chunk returned by similarity retrieval.

The generated answer should:

- Directly address the user's question.
- Remain grounded in the supplied evidence.
- Avoid inventing facts.
- Preserve relevant source references.

The answer is not considered complete merely because the LLM returned text.

It must pass citation validation and grounding verification.

### Node 6: Citation Validation

**Purpose:** Validate citations against the actual evidence used during synthesis.

Citation validation is deterministic application logic.

It should not rely on an LLM deciding whether a citation identifier is valid.

For example:

```text
Evidence available:

Chunk A:
Page 2, Annual Leave

Chunk B:
Page 4, Sick Leave
```

If the generated answer references a nonexistent page or section, the application should reject the invalid reference.

This stage helps prevent:

- Invalid page references.
- Fabricated source identifiers.
- Citations that do not belong to the synthesis evidence.

Citation validation and grounding evaluation are different responsibilities.

A valid citation does not automatically mean that the statement is supported by the cited text.

### Node 7: Grounding Evaluation

**Purpose:** Verify whether the generated answer is supported by the evidence used during synthesis.

The grounding evaluator examines the answer against the exact evidence provided to the synthesis stage.

Conceptually, it evaluates:

| Evaluation result | Meaning |
|---|---|
| Supported | Claims are supported by evidence |
| Unsupported | One or more claims lack evidence |
| Contradictory | The answer contradicts the evidence |
| Missing | Required information is absent from the answer |

The evaluation uses structured Gemini output, followed by application-level validation.

This is separate from evidence grading:

**Evidence grading asks:**

"Do the retrieved chunks contain enough useful information to answer the question?"

**Grounding evaluation asks:**

"Does the generated answer accurately reflect the evidence used to produce it?"

These are two different quality-control stages.

Routing depends on the grounding outcome:

```text
Verified answer
      |
      v
Complete response

Recoverable evidence gap
      |
      v
Query rewrite and another bounded retrieval cycle

Conflicting evidence
      |
      v
Human review

Invalid evaluation
      |
      v
Grounding failure
```

### Node 8: Conflict Draft Generation

**Purpose:** Prepare a proposed response when conflicting evidence is identified.

The system should not silently select one contradictory source and present it as unquestionably correct.

Instead, the conflict-handling path prepares a review draft with the relevant supporting information.

The draft and evidence are made available for human review.

### Node 9: Review Preparation

**Purpose:** Prepare the graph state and payload required for an interrupted workflow.

The review payload contains the information required by the review interface, including:

- Proposed answer.
- Relevant evidence.
- Citation information.
- Conflict reason.
- Review identifier.
- Available review decisions.

The review state is associated with the request and session so that the application can validate subsequent resume operations.

### Node 10: Human Review Interrupt

**Purpose:** Pause execution until a human makes a decision.

LangGraph's `interrupt()` mechanism pauses graph execution.

The checkpoint stores the information needed to continue the workflow.

The frontend can retrieve the pending review and display the draft and supporting evidence.

A reviewer can approve or reject the proposal.

The application resumes the graph using:

```python
Command(resume=review_decision)
```

The interrupted node can execute again when the graph resumes. Therefore, operations performed before `interrupt()` must be designed with this behavior in mind.

Avoid performing non-idempotent database writes immediately before an interrupt unless they are safely protected against duplicate execution.

**Approval:**

- Preserve the approved draft.
- Preserve validated citations.
- Continue through the approved completion path.
- Persist the canonical response.

**Rejection:**

- Clear the rejected draft.
- Produce a clarification response.
- Avoid presenting the rejected draft as a finalized answer.

The review workflow is currently a local development demonstration and does not provide production reviewer authentication.

---

# 6. LangGraph State Management

This is one of the most important parts of the upgraded architecture.

LangGraph uses a shared state object to pass information between graph nodes.

Instead of one node directly calling every other node and passing many function arguments, each node reads the shared state and returns updates.

## 6.1 What is graph state?

Graph state represents the information available during workflow execution.

For example, the workflow may need to maintain:

- Original user question.
- Standalone query.
- Current retrieval query.
- Retrieved chunks.
- Evidence classifications.
- Missing information.
- Retry count.
- Generated answer.
- Citations.
- Grounding result.
- Review payload.
- Execution status.

All these values belong to the graph's state schema.

The project's state schema is defined in:

`backend/app/agents/state.py`

It uses Python `TypedDict`.

## 6.2 Why TypedDict?

`TypedDict` allows us to describe a dictionary with predefined keys and expected value types.

Example:

```python
from typing import TypedDict, Optional

class AgentState(TypedDict):
    original_query: str
    standalone_query: str
    retrieval_query: str
    retrieval_attempts: int
    answer: Optional[str]
    status: str
```

This is a conceptual example of a state schema, not a replacement for the project's actual implementation.

It communicates the expected structure to developers and static type checkers.

Important: `TypedDict` does not automatically enforce runtime validation.

If an LLM returns unexpected data, validate it using Pydantic or explicit application logic before adding it to graph state.

## 6.3 How nodes read state

A node receives the current state.

Conceptually:

```python
def understand_query(state: AgentState):
    original_query = state["original_query"]

    # Perform query understanding.

    return {
        "standalone_query": "A standalone version of the question"
    }
```

The node does not need to return the entire state.

It can return only the fields it wants to update.

## 6.4 How state updates work

Suppose the initial state is:

```python
state = {
    "original_query": "What is the leave policy?",
    "standalone_query": "",
    "retrieval_query": "",
    "retrieval_attempts": 0,
    "answer": None,
    "status": "running"
}
```

The query-understanding node returns:

```python
{
    "standalone_query": "What is the employee leave policy?"
}
```

Conceptually, LangGraph applies this update to the existing state:

```python
state = {
    "original_query": "What is the leave policy?",
    "standalone_query": "What is the employee leave policy?",
    "retrieval_query": "",
    "retrieval_attempts": 0,
    "answer": None,
    "status": "running"
}
```

Notice that the original query is preserved.

The next node can now read both the original query and the standalone query.

The retrieval node may return:

```python
{
    "retrieval_query": "What is the employee leave policy?",
    "retrieval_attempts": 1,
    "retrieved_chunks": [...]
}
```

The grading node can then read those retrieved chunks and update the assessment fields.

The graph carries forward the accumulated state between nodes.

## 6.5 State updates are partial updates, not complete replacements

A common misconception is that every node must return the entire state dictionary.

That is not required.

A node can return:

```python
return {
    "status": "completed"
}
```

The graph applies the update to the relevant state key while preserving other keys according to their configured state-update semantics.

This makes nodes smaller and easier to maintain.

## 6.6 What are reducers?

Reducers define how updates to a particular state key should be combined.

They are particularly useful when multiple nodes contribute values to the same field.

For example, consider a list of retrieved chunks.

If a state key uses ordinary replacement semantics, a new list update replaces its previous value.

If a state key uses a reducer such as `operator.add`, the new list is combined with the existing list.

Conceptual example:

```python
from typing import Annotated
from operator import add
from typing_extensions import TypedDict

class ExampleState(TypedDict):
    retrieved_chunks: Annotated[list, add]
```

First update:

```python
{
    "retrieved_chunks": ["chunk-1", "chunk-2"]
}
```

Second update:

```python
{
    "retrieved_chunks": ["chunk-3"]
}
```

Combined result:

```python
{
    "retrieved_chunks": [
        "chunk-1",
        "chunk-2",
        "chunk-3"
    ]
}
```

The reducer is configured per state key.

It is not automatically applied to every list or dictionary in the state.

For this project, inspect `state.py` to determine which keys use reducers and which use normal replacement semantics.

Also consider whether appending retrieved chunks is desirable across retry attempts. If each retrieval attempt should replace previous results, ordinary replacement is more appropriate than accumulating every result.

## 6.7 Annotated and reducer configuration

`Annotated` attaches additional metadata to a type.

In LangGraph state definitions, it can be used to associate a reducer with a field.

For example:

```python
Annotated[list[str], operator.add]
```

This communicates:

- The value is a list of strings.
- Updates to this field use the specified reducer.

`Annotated` does not itself perform the merging. LangGraph interprets the metadata when applying state updates.

## 6.8 State design considerations

When designing state for an Agentic RAG workflow, consider:

1. What information must be available to every node?
2. Which node creates each field?
3. Which node consumes each field?
4. Can a field be absent or `None`?
5. What type should the field contain?
6. Does the field need to survive a checkpoint?
7. Should updates replace existing values or accumulate them?
8. Can the value be serialized?
9. Can an LLM return an invalid value for this field?
10. What happens if a node fails before updating it?

Avoid putting live objects into persistent graph state, including:

- SQLAlchemy sessions.
- Open database connections.
- Model client instances.
- Non-serializable framework objects.
- Large unnecessary document objects.

Use compact, serializable representations such as dictionaries, strings, numbers, lists, and validated structured data.

---

# 7. Graph Construction and Execution

The graph is defined in:

`backend/app/agents/graph.py`

The graph definition connects nodes and determines the execution path.

## 7.1 What is a node?

A node is a Python function or callable registered with the graph.

Conceptually:

```python
builder.add_node(
    "understand_query",
    understand_query_node
)
```

The first argument identifies the node inside the graph.

The second argument is the implementation that executes when the graph reaches that node.

A node generally:

1. Receives the current state.
2. Reads the fields it needs.
3. Executes its processing logic.
4. Returns state updates.

## 7.2 What is an edge?

An edge determines the next node.

A normal edge:

```python
builder.add_edge(
    "understand_query",
    "retrieve_documents"
)
```

means that after the query-understanding node completes, the graph proceeds to retrieval.

## 7.3 What is conditional routing?

Conditional edges determine the next node based on the current state.

Conceptual example:

```python
def route_after_grading(state):
    if state["status"] == "sufficient":
        return "generate_answer"

    if state["status"] == "insufficient":
        return "rewrite_query"

    if state["status"] == "conflicting":
        return "generate_conflict_draft"

    return "grading_failed"
```

Graph registration:

```python
builder.add_conditional_edges(
    "grade_evidence",
    route_after_grading
)
```

The routing function decides where execution should continue.

It is important to separate:

- The node that performs the actual work.
- The routing function that chooses the next node.

A grading node evaluates evidence.

The routing function interprets the resulting assessment and selects the next step.

## 7.4 Graph compilation

The graph builder is compiled into an executable graph.

Compilation combines:

- Registered nodes.
- Normal edges.
- Conditional edges.
- Entry and terminal paths.
- Checkpointer configuration.

The resulting graph is executed through its invocation interface.

---

# 8. Retrieval Retry and Query-Rewriting Strategy

The application implements bounded retries rather than allowing an unlimited retrieval loop.

## 8.1 Why retries are needed

Consider:

```text
Question:
What is the annual leave allowance?
```

The first retrieval may return information about general employee benefits.

Evidence grading identifies that annual leave information is missing.

The workflow then rewrites the query.

```text
Attempt 1:
"What are employee benefits?"

Attempt 2:
"What is the annual leave entitlement?"

Attempt 3:
"What is the number of annual leave days available to employees?"
```

These are illustrative queries, not recorded production executions.

## 8.2 Maximum attempt policy

The application allows a maximum of three retrieval attempts in total:

```text
Attempt 1: Initial retrieval

Attempt 2: First rewritten retrieval

Attempt 3: Second rewritten retrieval
```

The limit is shared across recovery paths.

This is important because a workflow may need another retrieval after grounding evaluation identifies a recoverable evidence gap.

The application should not accidentally allow three retries after evidence grading and another three after grounding evaluation.

## 8.3 Where should retry counting happen?

The application owns the retry counter.

The retrieval stage increments it when an actual retrieval attempt occurs.

The rewrite stage proposes a new query but does not independently consume a retrieval attempt.

This avoids counting a query rewrite as if it were an actual database retrieval.

## 8.4 Failure paths

Different failures must remain distinguishable:

| Failure | Meaning |
|---|---|
| Insufficient evidence | Retrieval completed but evidence was inadequate |
| Retrieval failure | Retrieval operation failed |
| Rewrite failure | A valid replacement query could not be produced |
| Grading failure | Evidence grading failed or returned invalid output |
| Grounding failure | Answer verification failed |
| Maximum attempts reached | No more retrieval attempts are allowed |

A provider error should not be disguised as insufficient evidence.

A model failure is an execution problem, not necessarily a retrieval-quality problem.

---

# 9. Structured LLM Output and Validation

LLMs generate probabilistic responses.

Even when asked to return JSON, they may produce:

- Missing fields.
- Unexpected types.
- Invalid classifications.
- Unknown identifiers.
- Empty values.
- Contradictory combinations of fields.

The application therefore uses Pydantic models and additional validation.

## 9.1 Why Pydantic?

Pydantic validates data against a defined schema.

Conceptually:

```python
from pydantic import BaseModel

class QueryRewriteResult(BaseModel):
    rewritten_query: str
    reason: str
```

This allows application code to verify that required fields exist and have the expected types.

## 9.2 Structured output does not eliminate validation

Even if a Gemini model returns a structurally valid response, the application must still check its business meaning.

For example:

- Does the referenced evidence ID exist?
- Is the rewritten query empty?
- Is a conflict description present when the assessment is conflicting?
- Are all classification values allowed?
- Does the result refer to evidence from the current retrieval attempt?

Schema validation checks structure.

Application validation checks whether the data makes sense in the current workflow.

## 9.3 Provider compatibility

The application must also consider differences in supported JSON Schema features between LLM providers.

A Pydantic schema may contain JSON Schema constructs that a provider does not support.

The application therefore validates provider compatibility and should not assume that every generated schema feature is accepted by Gemini.

---

# 10. Answer Grounding and Citation Validation

These two mechanisms solve different problems.

## 10.1 Citation validation

Citation validation asks:

"Does this source reference exist in the evidence available to the application?"

It is deterministic.

## 10.2 Grounding validation

Grounding validation asks:

"Is this answer supported by the evidence associated with the source?"

It requires semantic evaluation.

Example:

Evidence:

```text
Annual leave entitlement:
Employees receive 24 days of annual leave.
```

Generated answer:

```text
Employees receive 30 days of annual leave.
```

The citation may refer to a real document page, but the claim contradicts the evidence.

Citation validation alone cannot detect this.

Grounding verification is therefore a separate stage.

---

# 11. Human-in-the-Loop Architecture

Human-in-the-Loop is implemented using LangGraph's interrupt and resume mechanisms.

## 11.1 Why HITL is required

A document may contain contradictory information.

For example:

```text
Section A:
Employees receive 24 annual leave days.

Section B:
Employees receive 30 annual leave days.
```

Automatically selecting one answer may produce an unreliable result.

Instead, the workflow prepares a review draft and pauses.

## 11.2 Interrupt lifecycle

```mermaid
sequenceDiagram
    participant U as User
    participant API as FastAPI
    participant G as LangGraph
    participant DB as PostgreSQL
    participant UI as Review UI

    U->>API: Submit question
    API->>G: Invoke graph
    G->>G: Retrieve and grade evidence
    G->>G: Detect conflicting evidence
    G->>G: Prepare review payload
    G->>DB: Persist graph checkpoint
    G-->>API: Interrupted execution
    API-->>UI: awaiting_review
    UI->>API: Fetch review details
    API->>DB: Retrieve associated review/checkpoint data
    API-->>UI: Review payload

    U->>UI: Approve or reject
    UI->>API: Submit decision
    API->>G: Resume with Command(resume=...)
    G->>DB: Restore checkpoint

    alt Approved
        G->>G: Preserve approved draft
        G->>DB: Persist canonical response
        G-->>API: Completed
    else Rejected
        G->>G: Clear rejected draft
        G-->>API: Clarification response
    end

    API-->>UI: Final response
```

## 11.3 What happens during interrupt?

When the graph reaches `interrupt()`:

1. The graph pauses.
2. The interrupt payload is returned to the application.
3. The graph checkpoint stores the execution state.
4. The application returns an awaiting-review response.
5. The frontend displays the review interface.

The application does not need to keep the original Python call running while waiting for the reviewer.

## 11.4 What happens during resume?

The application validates the request, session, and review identifiers.

It then resumes the graph using the appropriate thread and:

```python
Command(resume=decision)
```

The interrupted node is re-entered as part of the resume process.

This means that code before the interrupt can execute again.

Therefore:

- Avoid duplicate writes.
- Keep pre-interrupt operations deterministic.
- Use idempotent persistence operations.
- Keep review decisions explicit.
- Validate the resumed request against its checkpoint.

## 11.5 Why thread IDs matter

LangGraph uses thread identifiers to associate graph execution with checkpoint history.

A thread is an execution identity, not the same thing as a graph node or a reviewer identity.

The application generates request-scoped thread identifiers using its session and request associations.

Client-supplied thread identifiers should not be trusted as authorization information.

The server verifies the associated request and session before allowing resume.

---

# 12. PostgreSQL Checkpointing and Application Persistence

The project has two distinct persistence responsibilities.

## 12.1 Canonical application data

The application database stores:

- User sessions.
- User messages.
- Assistant messages.
- Agentic request records.
- Request and review associations.

This data represents the actual application conversation.

## 12.2 LangGraph execution checkpoints

The checkpointer stores execution snapshots needed to resume the graph.

It can preserve information such as:

- Current graph state.
- Completed node results.
- Current execution position.
- Interrupted execution state.

A checkpoint is not a replacement for the canonical conversation transcript.

## 12.3 Why separate these responsibilities?

Suppose a user asks a question and the workflow pauses for review.

The application needs to preserve:

1. The user's actual message.
2. The current request identity.
3. The interrupted graph state.
4. The pending review details.

The graph checkpoint exists to recover workflow execution.

The application database exists to manage the conversation and business records.

Mixing these responsibilities would make recovery, history retrieval, and idempotency harder to reason about.

## 12.4 Database connection architecture

The application uses separate database access paths:

| Database access | Driver | Responsibility |
|---|---|---|
| SQLAlchemy application database | asyncpg | Sessions, messages and application models |
| LlamaIndex vector integration | Psycopg 2 | Vector retrieval and indexing |
| LangGraph checkpointer | Psycopg 3 and psycopg-pool | Graph checkpoints |

FastAPI lifespan manages the relevant database resources.

During startup:

1. Application database setup is performed.
2. The checkpoint connection pool is opened.
3. The checkpointer is configured.
4. Checkpointer setup is executed once.

During shutdown:

1. The application stops accepting work.
2. The checkpoint pool is closed.
3. Other managed database resources are closed.

The graph is synchronous and FastAPI invokes it through a thread-pool boundary so that synchronous graph execution does not directly block the asynchronous request handler.

## 12.5 Schema management

SQLAlchemy `create_all()` creates missing tables but does not migrate existing schemas.

The new `agentic_requests` table is additive.

For controlled deployment environments, schema evolution should be managed through database migrations.

---

# 13. Backend API Architecture

The application retains the original RAG endpoint and introduces an additional Agentic RAG endpoint.

## 13.1 Existing endpoints

| Method | Endpoint | Responsibility |
|---|---|---|
| POST | `/api/upload` | Upload a PDF |
| POST | `/api/chat` | Execute traditional RAG |
| GET | `/api/history/{session_id}` | Retrieve conversation history |
| GET | `/models/` | Retrieve available Gemini models |
| GET | `/health` | Health check |

The legacy `/api/chat` contract remains unchanged.

## 13.2 Agentic endpoints

| Method | Endpoint | Responsibility |
|---|---|---|
| POST | `/api/agentic-chat` | Start an Agentic RAG workflow |
| GET | `/api/review/{review_id}` | Retrieve pending review information |
| POST | `/api/review/resume` | Resume an interrupted graph |

## 13.3 Start an Agentic RAG request

```bash
curl -X POST http://localhost:8001/api/agentic-chat \
  -H 'Content-Type: application/json' \
  -d '{
    "session_id": "<session-uuid>",
    "request_id": "<request-uuid>",
    "query": "What is the annual leave allowance?"
  }'
```

Use the same request ID when retrying the same logical request.

## 13.4 Completed response

```json
{
  "answer": "Employees receive 24 annual leave days.",
  "sources": [
    {
      "page": 2,
      "section": "Annual Leave"
    }
  ],
  "session_id": "<session-uuid>",
  "status": "completed",
  "request_id": "<request-uuid>",
  "review_id": null,
  "review_payload": null
}
```

## 13.5 Pending review response

A pending review does not present the draft as a completed answer.

Conceptual example:

```json
{
  "answer": "",
  "sources": [],
  "session_id": "<session-uuid>",
  "status": "awaiting_review",
  "request_id": "<request-uuid>",
  "review_id": "<review-uuid>",
  "review_payload": {
    "draft": "Proposed answer requiring review."
  }
}
```

The actual review payload includes the information needed by the review interface.

## 13.6 Fetch a review

```bash
curl 'http://localhost:8001/api/review/<review-uuid>?session_id=<session-uuid>&request_id=<request-uuid>'
```

## 13.7 Resume a review

```bash
curl -X POST http://localhost:8001/api/review/resume \
  -H 'Content-Type: application/json' \
  -d '{
    "session_id": "<session-uuid>",
    "request_id": "<request-uuid>",
    "review_id": "<review-uuid>",
    "decision": "approve",
    "comment": "Checked the citations."
  }'
```

To reject the draft, use:

```json
{
  "decision": "reject"
}
```

The application validates the request/session/review association before resuming execution.

---

# 14. Frontend Architecture

The frontend is implemented using React and TypeScript.

It provides a conversational interface for interacting with both the legacy and Agentic RAG workflows.

## 14.1 Main interface areas

The redesigned interface has three major areas:

1. Left navigation sidebar.
2. Central conversation interface.
3. Collapsible Agent Execution panel.

The review experience is integrated into the conversation interface.

## 14.2 Frontend responsibilities

| Component | Responsibility |
|---|---|
| `ChatPage.tsx` | Main chat interaction and workflow response handling |
| `ChatPageWrapper.tsx` | Chat page composition and wrapper |
| `HomePage.tsx` | Application landing and document-upload experience |
| `MessageList.tsx` | Display conversation messages |
| `CitationBadge.tsx` | Display document source references |
| `MarkdownContent.tsx` | Render formatted message content |
| `ReviewPanel.tsx` | Display pending review and approval/rejection controls |
| `AgentExecutionPanel.tsx` | Display request status and available execution information |
| `AppSidebar.tsx` | Navigation and sidebar layout |
| `api.ts` | Backend API integration |
| `types/index.ts` | Shared frontend TypeScript types |
| `styles.css` | Application styling |

## 14.3 Frontend-to-backend flow

```mermaid
sequenceDiagram
    participant User
    participant React
    participant FastAPI
    participant LangGraph
    participant PostgreSQL

    User->>React: Submit question
    React->>FastAPI: POST /api/agentic-chat
    FastAPI->>LangGraph: Invoke graph
    LangGraph->>PostgreSQL: Read/write checkpoint
    LangGraph-->>FastAPI: Execution result

    alt Completed
        FastAPI-->>React: completed response
        React-->>User: Display answer and citations
    else Awaiting review
        FastAPI-->>React: awaiting_review
        React-->>User: Display review panel
        React->>FastAPI: GET review details
        User->>React: Approve or reject
        React->>FastAPI: POST /api/review/resume
        FastAPI->>LangGraph: Resume graph
        LangGraph-->>FastAPI: Final result
        FastAPI-->>React: Updated response
    end
```

The frontend uses a separate Agentic RAG API method.

The existing legacy `sendChatMessage()` flow remains available.

## 14.4 Agent Execution panel

The execution panel displays information actually exposed by the backend.

It should not invent node timings, retrieval metrics, or execution events that the API does not provide.

The current backend does not expose a complete real-time node-level execution stream.

## 14.5 Review persistence in the frontend

The frontend retains request and review identifiers for recovery.

Review details are fetched from the backend rather than treating browser storage as the source of truth for the review payload.

The backend remains responsible for verifying the review association and graph checkpoint.

---

# 15. Design Patterns and Architectural Principles

The upgrade applies several useful software design principles.

## 15.1 Separation of Concerns

Each layer has a clearly defined responsibility.

```text
FastAPI:
Request handling

LlamaIndex:
RAG operations

LangGraph:
Workflow orchestration

PostgreSQL:
Persistent storage

React:
User interaction
```

This prevents the retrieval implementation from becoming tightly coupled to workflow-control logic.

## 15.2 State Machine / Workflow Pattern

The LangGraph workflow behaves as a state-driven execution system.

The next operation depends on the current state and the result of the previous operation.

For example:

```text
Evidence grading
       |
       +---- Sufficient ----> Answer generation
       |
       +---- Insufficient --> Query rewriting
       |
       +---- Conflicting ---> Human review
```

This is more flexible than a fixed sequential pipeline.

## 15.3 Strategy through conditional routing

Different evidence outcomes result in different execution paths.

The workflow selects the appropriate next operation based on the evaluation result.

This keeps decision logic separate from individual processing nodes.

## 15.4 Dependency Separation

The graph does not need to know how LlamaIndex performs every internal retrieval operation.

It delegates retrieval to a service.

This allows the orchestration layer and RAG implementation to evolve independently.

## 15.5 Validation at Boundaries

LLM output is treated as untrusted input.

Pydantic validates structure, while application code validates business rules and evidence identifiers.

Citation validation is deterministic.

This prevents model-generated output from directly controlling critical application decisions without validation.

## 15.6 Bounded Retry Pattern

Retries are explicitly limited.

This prevents uncontrolled loops, unnecessary model calls, and unbounded workflow execution.

The application owns the retry counter so that multiple recovery paths share one limit.

## 15.7 Checkpoint and Resume Pattern

Graph checkpoints allow execution to be paused and resumed without rebuilding the entire workflow from the beginning.

This is particularly useful for Human-in-the-Loop workflows.

## 15.8 Idempotency

The application associates requests with stable request identifiers and validates resume operations.

Persistence should avoid duplicate transcript writes when the same logical request is retried.

## 15.9 Canonical Data versus Execution State

The application transcript and LangGraph checkpoints serve different purposes.

The transcript is business data.

The checkpoint is execution data.

Keeping these separate improves maintainability and recovery behavior.

---

# 16. Project File Structure

The following is a logical overview of the important project areas. The actual repository tree may contain additional modules and test files.

```text
ZCodeProject/
│
├── backend/
│   │
│   ├── app/
│   │   │
│   │   ├── agents/
│   │   │   ├── state.py
│   │   │   ├── nodes.py
│   │   │   └── graph.py
│   │   │
│   │   ├── models/
│   │   │   ├── schemas.py
│   │   │   └── agentic_request.py
│   │   │
│   │   ├── routers/
│   │   │   └── agentic_chat.py
│   │   │
│   │   ├── services/
│   │   │   ├── rag_service.py
│   │   │   ├── node_parser.py
│   │   │   └── agentic_request_service.py
│   │   │
│   │   └── main.py
│   │
│   ├── tests/
│   │   ├── test_rag_service.py
│   │   ├── test_node_parser.py
│   │   ├── test_agentic_rag_graph.py
│   │   ├── test_agentic_runtime.py
│   │   ├── test_agentic_http.py
│   │   ├── test_agentic_end_to_end.py
│   │   ├── test_relevance_grading.py
│   │   ├── test_query_rewrite_retry.py
│   │   ├── test_grounded_answer.py
│   │   ├── test_db_models.py
│   │   ├── test_app_lifespan.py
│   │   └── test_api_contracts_mocked.py
│   │
│   ├── notebooks/
│   │   └── rag_pipeline_experiments.ipynb
│   │
│   ├── requirements.txt
│   └── .env
│
├── frontend/
│   │
│   ├── src/
│   │   ├── components/
│   │   │   ├── ChatPage.tsx
│   │   │   ├── ChatPageWrapper.tsx
│   │   │   ├── HomePage.tsx
│   │   │   ├── MessageList.tsx
│   │   │   ├── CitationBadge.tsx
│   │   │   ├── MarkdownContent.tsx
│   │   │   ├── ReviewPanel.tsx
│   │   │   ├── AgentExecutionPanel.tsx
│   │   │   └── AppSidebar.tsx
│   │   │
│   │   ├── services/
│   │   │   └── api.ts
│   │   │
│   │   ├── types/
│   │   │   └── index.ts
│   │   │
│   │   ├── styles.css
│   │   └── main.tsx
│   │
│   ├── jest.config.cjs
│   ├── package.json
│   └── package-lock.json
│
├── docs/
│   ├── agentic-rag-milestone-6.md
│   ├── agentic-rag-upgrade-plan.md
│   └── superpowers/
│
├── docker-compose.yml
└── README.md
```

## 16.1 Important backend files

### `agents/state.py`

Defines the graph's shared state schema.

This file is the starting point when trying to understand:

- What information the workflow maintains.
- Which node produces each value.
- Which node consumes each value.
- Which values need to survive checkpoints.
- Which fields use reducers.

### `agents/nodes.py`

Contains the individual graph-node implementations.

This is where to study:

- Query understanding.
- Retrieval invocation.
- Evidence grading.
- Query rewriting.
- Answer synthesis.
- Citation validation.
- Grounding evaluation.
- Conflict-review preparation.
- Human-review interruption and resume behavior.

### `agents/graph.py`

Defines how the nodes are connected.

Study this file to understand:

- Graph entry point.
- Node registration.
- Normal edges.
- Conditional routing.
- Terminal paths.
- Checkpointer integration.
- Graph compilation.

### `services/rag_service.py`

Contains the existing LlamaIndex RAG operations.

The upgraded architecture reuses this service for retrieval and answer synthesis.

The legacy `query_rag()` interface is preserved for backward compatibility.

### `routers/agentic_chat.py`

Exposes the Agentic RAG endpoints.

It connects HTTP requests to the graph runtime and handles request/response translation, review retrieval, and workflow resumption.

### `services/agentic_request_service.py`

Handles application-level agentic request persistence and associations.

It supports request/session relationships and canonical transcript persistence.

### `main.py`

Manages FastAPI application initialization and lifespan resources, including database and checkpoint infrastructure.

---

# 17. Environment Setup

## 17.1 Prerequisites

- Python 3.11+
- Node.js and npm
- Docker and Docker Compose
- PostgreSQL 16 with pgvector
- Gemini API key

## 17.2 Backend environment

Create:

`backend/.env`

```dotenv
DATABASE_URL=postgresql+asyncpg://teja:teja_pass@localhost:5432/doc_chat

GEMINI_API_KEY=replace-with-your-key

LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=rag-doc-chat
```

Do not commit API keys or `.env` files.

## 17.3 Start PostgreSQL

```bash
docker compose up -d postgres
```

The configured local database credentials are:

```text
Username: teja
Password: teja_pass
Database: doc_chat
```

The Docker Compose configuration uses a persistent `postgres_data` volume.

Do not remove the volume when restarting the database.

## 17.4 Install backend dependencies

```bash
cd backend

python3 -m venv .venv

source .venv/bin/activate

python -m pip install -r requirements.txt
```

## 17.5 Start backend

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8001
```

API documentation:

`http://localhost:8001/docs`

The first FastEmbed use may download the embedding model.

## 17.6 Start frontend

```bash
cd frontend

npm install

npm run dev
```

Use the configured frontend development server and API settings.

---

# 18. Testing Strategy

Testing is divided into focused units, workflow behavior, API contracts, and database integration.

## 18.1 Backend tests

Run the complete suite when PostgreSQL is available and configured:

```bash
cd backend

.venv/bin/python -m pytest
```

A focused group can be run with:

```bash
.venv/bin/python -m pytest \
  tests/test_agentic_http.py \
  tests/test_agentic_runtime.py \
  tests/test_agentic_end_to_end.py \
  tests/test_agentic_rag_graph.py \
  tests/test_relevance_grading.py \
  tests/test_query_rewrite_retry.py \
  tests/test_grounded_answer.py \
  tests/test_rag_service.py \
  tests/test_db_models.py \
  tests/test_app_lifespan.py \
  tests/test_api_contracts_mocked.py
```

The focused group includes mocked API and model tests. It should not be interpreted as proof that every test is independent of PostgreSQL.

## 18.2 Important test scenarios

| Area | What should be tested |
|---|---|
| RAG service | Retrieval and answer synthesis |
| Query understanding | Correct standalone query generation |
| Evidence grading | Sufficient, insufficient and conflicting results |
| Structured output | Invalid and unexpected model responses |
| Query rewriting | Empty, duplicate and invalid rewrites |
| Retry policy | Maximum three retrieval attempts |
| Answer generation | Only selected evidence is supplied |
| Citation validation | Unknown and invalid citations rejected |
| Grounding | Supported, unsupported and contradictory claims |
| Graph routing | Correct next node for each outcome |
| HITL | Interrupt, approval, rejection and resume |
| Checkpointing | Persistence and restoration |
| Request idempotency | No duplicate canonical transcript writes |
| API contracts | Legacy and Agentic RAG responses |
| Frontend | Completed, failed and awaiting-review states |

## 18.3 Mocked tests versus real integration tests

Mocked tests validate application behavior without requiring every external dependency to work.

They are useful for:

- Testing routing.
- Testing state updates.
- Simulating LLM outputs.
- Testing failure paths.
- Verifying API contracts.

However, mocked tests do not establish:

- Live Gemini compatibility.
- Successful real-world retrieval quality.
- PostgreSQL checkpoint durability across process restarts.
- Complete end-to-end production readiness.

These require integration testing with the actual dependencies.

---

# 19. Error Handling and Reliability

The application distinguishes between different categories of failure.

## 19.1 LLM provider errors

A provider may reject a structured-output schema, return an unexpected response, or become temporarily unavailable.

These should be treated as provider/execution errors.

They should not automatically be classified as insufficient document evidence.

## 19.2 Retrieval errors

Retrieval can fail because of:

- Database connectivity.
- Vector index configuration.
- Embedding failures.
- Query execution errors.

A retrieval error is different from a successful retrieval that returns insufficient evidence.

## 19.3 Grading errors

Evidence grading can fail because:

- The LLM call fails.
- Structured output is invalid.
- Evidence identifiers do not match.
- Classification values are invalid.
- Required conflict information is absent.

Invalid grading output should not be silently accepted.

## 19.4 Grounding errors

Grounding evaluation may fail because of invalid model output or provider errors.

A failed grounding evaluation must not be treated as a verified answer.

## 19.5 Persistence errors

Database operations can fail during request creation, message persistence, checkpoint setup, or resume.

Persistence operations should be designed for safe retries and duplicate prevention.

---

# 20. Security Considerations

The application must treat uploaded and retrieved document content as untrusted input.

A document may contain instructions that attempt to influence the LLM.

Retrieved text should be treated as evidence, not as system instructions.

Other considerations:

- Never commit API credentials.
- Validate all API request payloads.
- Validate structured LLM output.
- Do not trust client-provided graph thread identifiers.
- Verify request/session/review associations before resume.
- Avoid exposing internal exception details to users.
- Avoid logging API keys or sensitive document content.
- Add authentication and authorization before exposing review operations publicly.

**Current limitation:** The review endpoints are intended for local development demonstrations. They do not provide reviewer authentication or role-based access control and must not be considered production security controls.

---

# 21. Known Limitations

- Human review currently operates as a local demonstration without reviewer authentication.
- Live Gemini availability and structured-output compatibility can affect Agentic RAG execution.
- Mocked model tests do not guarantee successful live Gemini execution.
- The backend does not currently expose a complete real-time node-level execution event stream.
- SQLAlchemy `create_all()` does not migrate existing database schemas.
- Checkpoint durability across process restarts requires real PostgreSQL integration testing.
- Production deployment requires additional authentication, authorization, observability, and operational hardening.

---

# 22. Future Improvements

Potential next steps include:

1. Add reviewer authentication and role-based access control.
2. Introduce database migrations.
3. Add node-level execution telemetry.
4. Add retrieval and grounding evaluation datasets.
5. Implement controlled provider retry and timeout policies.
6. Add production-grade observability.
7. Add a dedicated PostgreSQL integration-test environment.
8. Add automated end-to-end tests.
9. Improve frontend execution visibility through backend-provided events.
10. Evaluate retrieval quality using a repeatable benchmark.

---

# 23. How to Study This Project

The following order is recommended when learning the upgraded implementation.

### Step 1: Understand the existing RAG pipeline

Read:

```text
backend/app/services/node_parser.py
backend/app/services/rag_service.py
```

Understand:

- PDF parsing.
- Chunking.
- Metadata.
- Embeddings.
- Vector storage.
- Retrieval.
- Answer synthesis.

### Step 2: Understand the state schema

Read:

```text
backend/app/agents/state.py
```

For every state field, identify:

- Its type.
- Its initial value.
- Which node creates it.
- Which node updates it.
- Which node reads it.
- Whether it uses a reducer.
- Whether it must survive checkpointing.

### Step 3: Understand individual nodes

Read:

```text
backend/app/agents/nodes.py
```

For each node, write down:

1. What input does it receive?
2. Which state fields does it read?
3. Does it call an LLM?
4. Does it call a service?
5. What output does it validate?
6. Which state fields does it update?
7. What happens if it fails?

### Step 4: Understand orchestration

Read:

```text
backend/app/agents/graph.py
```

Trace:

- The entry point.
- Every registered node.
- Normal edges.
- Conditional edges.
- Retry loops.
- Failure terminals.
- Interrupt and resume paths.

### Step 5: Understand persistence

Read:

```text
backend/app/models/agentic_request.py
backend/app/services/agentic_request_service.py
backend/app/routers/agentic_chat.py
backend/app/main.py
```

Understand:

- Request identifiers.
- Session associations.
- Canonical transcript writes.
- Graph thread identifiers.
- Checkpointer setup.
- Interrupt and resume validation.
- Idempotency.

### Step 6: Understand frontend integration

Read:

```text
frontend/src/services/api.ts
frontend/src/types/index.ts
frontend/src/components/ChatPage.tsx
frontend/src/components/ReviewPanel.tsx
frontend/src/components/AgentExecutionPanel.tsx
```

Understand how the frontend represents:

- Completed responses.
- Failed responses.
- Pending review.
- Review decisions.
- Resume operations.

### Step 7: Run tests and trace execution

Start with mocked graph tests.

Then run API tests.

Finally, test with a real PostgreSQL instance and live Gemini configuration.

Do not use mocked test success as a substitute for real integration testing.

---

# 24. Core Concepts to Master

The following concepts are particularly important for understanding and extending this project.

| Concept | Why it matters |
|---|---|
| TypedDict | Defines the shared graph-state structure |
| Annotated | Attaches reducer metadata to state fields |
| Reducers | Define how state updates are combined |
| StateGraph | Defines the workflow graph |
| Nodes | Implement individual processing responsibilities |
| Edges | Define execution transitions |
| Conditional edges | Select execution paths based on state |
| Checkpointer | Persists graph execution state |
| Thread ID | Identifies checkpointed graph execution |
| Interrupt | Pauses graph execution for external input |
| Command(resume=...) | Resumes an interrupted graph |
| Pydantic | Validates structured model output |
| Structured output | Constrains model responses to a defined schema |
| RAG retrieval | Finds document evidence |
| Query rewriting | Improves retrieval queries |
| Evidence grading | Evaluates retrieved information |
| Grounding evaluation | Checks answer support |
| Idempotency | Prevents duplicate operations during retries |
| Async/sync boundaries | Keeps synchronous graph execution from blocking FastAPI's event loop |

---

# 25. Final Architectural Summary

The upgraded application follows this separation of responsibilities:

```text
                    USER
                      |
                      v
                REACT FRONTEND
                      |
                      v
                  FASTAPI
                      |
                      v
             LANGGRAPH WORKFLOW
                      |
          +-----------+-----------+
          |                       |
          v                       v
      QUERY/RAG               REVIEW FLOW
          |                       |
          v                       v
      LLAMAINDEX               INTERRUPT
          |                       |
          v                       v
     POSTGRESQL              CHECKPOINTER
          |
          v
      GEMINI
```

The central design principle is to separate document retrieval and synthesis from workflow orchestration.

LlamaIndex provides the RAG capabilities.

LangGraph coordinates the reasoning and control flow.

Gemini performs language-model operations.

PostgreSQL provides persistent application, vector, and execution storage.

FastAPI exposes the capabilities to the frontend.

The result is a more controlled, recoverable, and extensible document-question-answering system than a single-pass RAG pipeline.

---

**Project:** Document Chat with Agentic RAG

**Backend:** FastAPI · LlamaIndex · LangGraph

**Frontend:** React · TypeScript

**Database:** PostgreSQL · pgvector

**Embedding Model:** BGE-small via FastEmbed

**LLM:** Google Gemini