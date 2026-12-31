# Gemini-only RAG Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace Ollama/OpenAI with Gemini as the single LLM, switch embeddings to torch-free fastembed, add section-aware chunk metadata, and keep docker-compose as the deployment mode.

**Architecture:** Gemini-only model registry behind the existing factory; a new `document_processor` module owns section detection + metadata enrichment at indexing time; Chroma stores section/page/chunk_index metadata per chunk; the API collapses from (provider, model_id) to model_id only; sources become `{page, section}` dicts end-to-end (JSONB column already stores arbitrary JSON).

**Tech Stack:** FastAPI, LangChain 1.x (LCEL), `langchain-google-genai` (ChatGoogleGenerativeAI), `langchain-fastembed` (FastEmbedEmbeddings, BAAI/bge-small-en-v1.5 ONNX), ChromaDB, React + TypeScript + axios, pytest + httpx.

**Spec:** `docs/superpowers/specs/2026-08-29-gemini-fastembed-metadata-design.md`

**Conventions for this repo:**
- Backend venv: `backend/.venv` — run all backend commands from `/Users/saiteja/ZCodeProject/backend` as `.venv/bin/python -m pytest` etc.
- Tests run against the real database via `backend/.env` DATABASE_URL (compose postgres must be up, or tests will fail on DB connection — run `docker compose up -d postgres` first if needed).
- Never commit `backend/.env` (it holds real secrets).

---

### Task 1: Update dependencies and rebuild the venv

**Files:**
- Modify: `backend/requirements.txt`

- [ ] **Step 1: Rewrite `backend/requirements.txt`**

Replace the RAG + database sections. Full new file content (leave the header comments, remove `langchain-ollama`, `langchain-openai`, `langchain-huggingface`, `sentence-transformers`; add the two new packages initially WITHOUT pins on the two new lines):

```text
# ── Web framework ──────────────────────────────────────────────
fastapi==0.115.0
uvicorn[standard]==0.30.6
python-multipart==0.0.9          # required by FastAPI for file uploads

# ── Config / env ───────────────────────────────────────────────
pydantic==2.10.3
pydantic-settings==2.11.0
python-dotenv==1.0.1             # notebook reads backend/.env via load_dotenv

# ── Database (async) ───────────────────────────────────────────
sqlalchemy==2.0.35
asyncpg==0.30.0                  # async PostgreSQL driver
psycopg2-binary==2.9.10          # sync fallback (used by some tooling)

# ── RAG pipeline ───────────────────────────────────────────────
# Pin the top-level langchain packages and let pip resolve a compatible
# langchain-core across the whole family (avoids the 0.x vs 1.x split).
langchain==1.3.13
langchain-chroma==1.1.0
langchain-community==0.4.2       # PyPDFLoader + other community integrations
langchain-google-genai           # Gemini LLM (pin the version pip resolves below)
langchain-fastembed              # ONNX embeddings, no torch (pin resolved version)
pypdf==5.0.1                     # version dictated by langchain-chroma (>=1.3.5)

# ── Notebook / testing ─────────────────────────────────────────
ipykernel==6.29.5                # Jupyter kernel for the experiments notebook
pytest==8.3.3
pytest-asyncio==0.24.0
httpx==0.27.2                    # async client for testing FastAPI
```

- [ ] **Step 2: Rebuild the venv (frees ~1 GB of torch)**

```bash
cd /Users/saiteja/ZCodeProject/backend
python3 -m venv --clear .venv
.venv/bin/pip install --quiet -r requirements.txt
```

Expected: installs cleanly (no compilation — both new packages ship wheels; if `langchain-fastembed` fails to resolve, run `.venv/bin/pip install fastembed` and note it — the import path in Task 4 stays the same).

- [ ] **Step 3: Pin the resolved versions**

```bash
.venv/bin/pip freeze | grep -Ei "langchain-google-genai|langchain-fastembed|fastembed"
```

Edit `requirements.txt` to pin each to the resolved version, e.g. `langchain-google-genai==X.Y.Z` and `langchain-fastembed==X.Y.Z`.

- [ ] **Step 4: Smoke-import the new stack**

```bash
.venv/bin/python -c "
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_fastembed import FastEmbedEmbeddings
print('imports OK')
"
```

Expected: `imports OK` (first fastembed import may download the ONNX runtime deps).

- [ ] **Step 5: Commit**

```bash
cd /Users/saiteja/ZCodeProject
git add backend/requirements.txt
git commit -m "chore: swap deps to gemini + fastembed, drop torch/ollama/openai"
```

---

### Task 2: Gemini-only config + model factory

**Files:**
- Modify: `backend/app/core/config.py`
- Modify: `backend/app/services/llm_factory.py` (full rewrite)
- Create: `backend/tests/test_llm_factory.py`

- [ ] **Step 1: Write the failing tests**

Create `backend/tests/test_llm_factory.py`:

```python
"""Tests for the Gemini-only model factory."""
import pytest

from app.core.config import settings
from app.services import llm_factory


def test_available_models_are_gemini_only():
    ids = [m.id for m in llm_factory.AVAILABLE_MODELS]
    assert ids == ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite"]


def test_model_info_has_no_provider_field():
    model = llm_factory.AVAILABLE_MODELS[0]
    assert not hasattr(model, "provider")


def test_get_default_model_returns_model_string():
    assert llm_factory.get_default_model() == settings.default_llm_model
    assert isinstance(llm_factory.get_default_model(), str)


def test_create_llm_builds_gemini_model(monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    llm = llm_factory.create_llm("gemini-2.5-flash", temperature=0.3)
    assert llm.model == "gemini-2.5-flash"


def test_create_llm_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        llm_factory.create_llm("gpt-4o")


def test_get_model_by_id_finds_gemini():
    model = llm_factory.get_model_by_id("gemini-2.5-pro")
    assert model is not None
    assert model.name == "Gemini 2.5 Pro"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /Users/saiteja/ZCodeProject/backend
.venv/bin/python -m pytest tests/test_llm_factory.py -v
```

Expected: FAIL/ERROR (no `gemini_api_key` in settings; `create_llm` still takes provider; model names differ).

- [ ] **Step 3: Update `backend/app/core/config.py`**

Replace the field block inside `Settings` with:

```python
class Settings(BaseSettings):
    # These fields map 1:1 to keys in backend/.env
    database_url: str
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    frontend_origin: str = "http://localhost:5173"

    # Gemini API (https://aistudio.google.com/apikey)
    gemini_api_key: str = ""

    # Default LLM model
    default_llm_model: str = "gemini-2.5-flash"

    # Tell pydantic-settings to read from backend/.env
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
```

- [ ] **Step 4: Rewrite `backend/app/services/llm_factory.py`**

Full new content:

```python
"""Gemini model registry and factory.

Single provider (Google Gemini) with three selectable models. The frontend
model picker is driven by AVAILABLE_MODELS via GET /models/.
"""
from dataclasses import dataclass
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import settings


@dataclass
class ModelInfo:
    """Metadata about an available LLM model."""
    id: str
    name: str
    context_tokens: int | None = None
    description: str = ""


# Available models registry
AVAILABLE_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="gemini-2.5-flash",
        name="Gemini 2.5 Flash",
        context_tokens=1_048_576,
        description="Fast and capable default model",
    ),
    ModelInfo(
        id="gemini-2.5-pro",
        name="Gemini 2.5 Pro",
        context_tokens=1_048_576,
        description="Higher quality for complex questions",
    ),
    ModelInfo(
        id="gemini-2.5-flash-lite",
        name="Gemini 2.5 Flash-Lite",
        context_tokens=1_048_576,
        description="Fastest and cheapest",
    ),
]


def get_model_by_id(model_id: str) -> ModelInfo | None:
    """Find a model by its ID."""
    for model in AVAILABLE_MODELS:
        if model.id == model_id:
            return model
    return None


def create_llm(model_id: str, temperature: float = 0.3) -> Any:
    """Create a Gemini chat model instance.

    Args:
        model_id: Model identifier (must be in AVAILABLE_MODELS)
        temperature: Sampling temperature (0.0 to 1.0)

    Raises:
        ValueError: If model_id is unknown or GEMINI_API_KEY is not configured
    """
    if get_model_by_id(model_id) is None:
        raise ValueError(
            f"Unknown model: {model_id}. Available: {[m.id for m in AVAILABLE_MODELS]}"
        )
    if not settings.gemini_api_key:
        raise ValueError("Gemini API key not configured. Set GEMINI_API_KEY in .env")
    return ChatGoogleGenerativeAI(
        model=model_id,
        temperature=temperature,
        google_api_key=settings.gemini_api_key,
    )


def get_default_model() -> str:
    """Get the default model id from settings."""
    return settings.default_llm_model
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
.venv/bin/python -m pytest tests/test_llm_factory.py -v
```

Expected: 6 passed. (If `llm.model` attribute doesn't exist in the installed langchain-google-genai version, inspect `llm` and assert on the attribute that holds the model name.)

- [ ] **Step 6: Commit**

```bash
cd /Users/saiteja/ZCodeProject
git add backend/app/core/config.py backend/app/services/llm_factory.py backend/tests/test_llm_factory.py
git commit -m "feat: gemini-only model registry and factory"
```

---

### Task 3: Section-aware document processor

**Files:**
- Create: `backend/app/services/document_processor.py`
- Create: `backend/tests/test_document_processor.py`

- [ ] **Step 1: Write the failing tests**

Create `backend/tests/test_document_processor.py`:

```python
"""Tests for section detection and metadata-enriched chunking."""
from types import SimpleNamespace

from langchain_core.documents import Document

from app.services.document_processor import (
    _is_heading,
    detect_sections,
    process_pdf,
)


class TestIsHeading:
    def test_uppercase(self):
        assert _is_heading("EXPERIENCE") is True

    def test_title_case(self):
        assert _is_heading("Work Experience") is True

    def test_sentence_rejected(self):
        assert _is_heading("Built REST APIs using Node.js and FastAPI.") is False

    def test_empty_rejected(self):
        assert _is_heading("   ") is False

    def test_long_line_rejected(self):
        assert _is_heading("a" * 80) is False

    def test_lowercase_rejected(self):
        assert _is_heading("built rest apis") is False


class TestDetectSections:
    def test_splits_page_into_sections(self):
        page = Document(
            page_content=(
                "John Doe\n"
                "EXPERIENCE\n"
                "Built APIs at Acme Corp.\n"
                "EDUCATION\n"
                "B.Tech in ECE.\n"
            ),
            metadata={"source": "resume.pdf", "page": 0},
        )
        docs = detect_sections([page])
        sections = [d.metadata["section"] for d in docs]
        assert sections == ["Introduction", "EXPERIENCE", "EDUCATION"]

    def test_carries_section_across_pages(self):
        page1 = Document(
            page_content="SKILLS\nPython and FastAPI.\n",
            metadata={"source": "r.pdf", "page": 0},
        )
        page2 = Document(
            page_content="More skill details here.\n",
            metadata={"source": "r.pdf", "page": 1},
        )
        docs = detect_sections([page1, page2])
        assert docs[-1].metadata["section"] == "SKILLS"
        assert docs[-1].metadata["page"] == 1

    def test_metadata_includes_source_and_page(self):
        page = Document(
            page_content="Some body text.\n",
            metadata={"source": "r.pdf", "page": 3},
        )
        docs = detect_sections([page])
        assert docs[0].metadata["source"] == "r.pdf"
        assert docs[0].metadata["page"] == 3
        assert docs[0].metadata["section"] == "Introduction"


class TestProcessPdf:
    def _patch_loader(self, monkeypatch, pages):
        monkeypatch.setattr(
            "app.services.document_processor.PyPDFLoader",
            lambda path: SimpleNamespace(load=lambda: pages),
        )

    def test_chunks_carry_section_metadata_and_prefix(self, monkeypatch):
        self._patch_loader(
            monkeypatch,
            [
                Document(
                    page_content="EXPERIENCE\n" + "Built APIs at Acme Corp. " * 40,
                    metadata={"source": "resume.pdf", "page": 0},
                )
            ],
        )
        chunks = process_pdf("resume.pdf")
        assert len(chunks) > 1
        assert all(c.metadata["section"] == "EXPERIENCE" for c in chunks)
        assert all(
            c.page_content.startswith("resume > EXPERIENCE\n\n") for c in chunks
        )

    def test_chunk_index_is_sequential(self, monkeypatch):
        self._patch_loader(
            monkeypatch,
            [
                Document(
                    page_content="SKILLS\n" + "Python, FastAPI, React. " * 60,
                    metadata={"source": "r.pdf", "page": 0},
                )
            ],
        )
        chunks = process_pdf("r.pdf")
        assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))

    def test_no_sections_yields_no_chunks(self, monkeypatch):
        self._patch_loader(monkeypatch, [])
        assert process_pdf("empty.pdf") == []
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
.venv/bin/python -m pytest tests/test_document_processor.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.services.document_processor'`

- [ ] **Step 3: Create `backend/app/services/document_processor.py`**

```python
"""Section-aware PDF processing for RAG indexing.

Converts a PDF into chunks that know where they came from:
  PDF -> per-page section Documents (heading heuristics)
      -> character chunks (metadata inherited from section doc)
      -> section-prefixed page_content so embeddings and LLM context
         both carry document + section context.

Chunk metadata: {source, page, section, chunk_index}.
"""
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
# Headings like "EXPERIENCE" or "Work Experience" — short, no terminal
# punctuation, and every word capitalized (or all caps).
_MAX_HEADING_LEN = 60


def _is_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) >= _MAX_HEADING_LEN:
        return False
    if stripped.endswith((".", ",", ";", ":")):
        return False
    return stripped.isupper() or stripped.istitle()


def detect_sections(pages: list[Document]) -> list[Document]:
    """Group page text into section Documents using heading heuristics.

    The current section carries forward across page boundaries; a section
    that spans pages produces one Document per page (chunks stay page-true).

    NOTE (shipped deviation from original plan): the document's first text
    line counts as a heading only if ALL CAPS — otherwise title-case names
    like "John Doe" would become spurious section headers.
    """
    section_docs: list[Document] = []
    current = "Introduction"
    for page in pages:
        body: dict[str, list[str]] = {}
        order: list[str] = []
        for line in page.page_content.splitlines():
            if _is_heading(line):
                current = line.strip()
            if current not in body:
                body[current] = []
                order.append(current)
            body[current].append(line)
        for section in order:
            text = "\n".join(body[section]).strip()
            if text:
                section_docs.append(
                    Document(
                        page_content=text,
                        metadata={**page.metadata, "section": section},
                    )
                )
    return section_docs


def process_pdf(file_path: str) -> list[Document]:
    """Load a PDF and return metadata-enriched, section-prefixed chunks."""
    pages = PyPDFLoader(file_path).load()
    section_docs = detect_sections(pages)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(section_docs)

    doc_name = Path(file_path).stem
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.page_content = (
            f"{doc_name} > {chunk.metadata['section']}\n\n{chunk.page_content}"
        )
    return chunks
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
.venv/bin/python -m pytest tests/test_document_processor.py -v
```

Expected: 12 passed.

- [ ] **Step 5: Commit**

```bash
cd /Users/saiteja/ZCodeProject
git add backend/app/services/document_processor.py backend/tests/test_document_processor.py
git commit -m "feat: section-aware document processor with chunk metadata"
```

---

### Task 4: Rewrite rag_service (fastembed + model-only + section-aware indexing)

**Files:**
- Modify: `backend/app/services/rag_service.py` (full rewrite)

No unit tests here (embedding model download is too heavy for CI); correctness is covered by the router tests in Task 5 and the E2E check in Task 9. First fastembed use downloads `bge-small-en-v1.5` (~130 MB) once.

- [ ] **Step 1: Rewrite `backend/app/services/rag_service.py`**

Full new content:

```python
"""LangChain RAG pipeline — the heart of the project.

Uses LangChain 1.x LCEL (pipe-composed runnables).

Two stages:
  INDEXING : PDF -> section-aware chunks -> fastembed vectors -> ChromaDB
             (document_processor.process_pdf + build_rag_chain)
  QUERYING : question -> embed -> top-k chunks -> Gemini -> answer
             (query_rag_chain)

Single LLM provider (Gemini); the model is selectable per query.
"""
import os
from typing import Any

from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_community.embeddings import FastEmbedEmbeddings  # NOTE: langchain-fastembed pkg doesn't exist; community wrapper over fastembed

from app.core.config import settings
from app.services.document_processor import process_pdf
from app.services.llm_factory import create_llm, get_default_model

# Where ChromaDB persists its vector index. Relative default works both
# natively (cwd backend/) and in the container (cwd /app = mounted volume).
CHROMA_DIR = os.environ.get("CHROMA_DIR", "./chroma_db")

# In-memory registry of active retrieval chains, keyed by session_id.
# Each entry maps model_id -> (chain, retriever)
rag_chains: dict[str, dict[str, tuple[Any, Any]]] = {}


def _llm(model_id: str):
    """Create the Gemini LLM via the factory."""
    return create_llm(model_id, temperature=0.3)


def _embeddings() -> FastEmbedEmbeddings:
    """Local ONNX embeddings (downloads ~130MB on first use, then cached)."""
    return FastEmbedEmbeddings(model_name=settings.embedding_model)


def _build_chain(vectordb: Chroma, model_id: str) -> Any:
    """Build an LCEL retrieval chain over a Chroma vector store.

    LCEL pipe composition:
      {context, question} -> prompt -> llm -> string parser
    """
    retriever = vectordb.as_retriever(search_kwargs={"k": 10})

    prompt = PromptTemplate.from_template(
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | _llm(model_id)
        | StrOutputParser()
    )
    return chain, retriever


def build_rag_chain(file_path: str, session_id: str, model_id: str | None = None):
    """INDEXING stage: load a PDF into section-aware chunks, embed, store in
    ChromaDB, and build a retrieval chain ready to answer questions.

    Args:
        file_path: Path to the PDF file
        session_id: Unique session identifier
        model_id: LLM model (default model if None)
    """
    model_id = model_id or get_default_model()

    # 1+2. Load, detect sections, chunk with metadata
    chunks = process_pdf(file_path)

    # 3. Embed each chunk and persist to a per-session Chroma collection
    collection_name = f"session_{session_id.replace('-', '_')}"
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=_embeddings(),
        collection_name=collection_name,
        persist_directory=CHROMA_DIR,
    )

    # 4. Build the LCEL retrieval chain + keep the retriever for citations
    chain, retriever = _build_chain(vectordb, model_id)

    rag_chains.setdefault(session_id, {})[model_id] = (chain, retriever)
    return chain


def query_rag_chain(
    session_id: str,
    query: str,
    model_id: str | None = None,
) -> dict[str, Any]:
    """QUERYING stage: answer a question using the session's document.

    Args:
        session_id: Unique session identifier
        query: The user's question
        model_id: LLM model (uses default if None)

    Returns {"answer": str, "sources": [{"page": int, "section": str}]}.
    """
    model_id = model_id or get_default_model()

    cached = rag_chains.get(session_id, {}).get(model_id)
    if cached is None:
        # Reload from persisted Chroma collection (survives restarts)
        collection_name = f"session_{session_id.replace('-', '_')}"
        vectordb = Chroma(
            collection_name=collection_name,
            embedding_function=_embeddings(),
            persist_directory=CHROMA_DIR,
        )
        chain, retriever = _build_chain(vectordb, model_id)
        rag_chains.setdefault(session_id, {})[model_id] = (chain, retriever)
    else:
        chain, retriever = cached

    # 1. Get the answer from the LLM
    answer = chain.invoke(query)

    # 2. Separately fetch source docs for page + section citations
    source_docs = retriever.invoke(query)
    sources: list[dict[str, Any]] = []
    for doc in source_docs:
        source = {
            "page": int(doc.metadata.get("page", 0)),
            "section": str(doc.metadata.get("section", "unknown")),
        }
        if source not in sources:
            sources.append(source)

    return {"answer": str(answer).strip(), "sources": sources}


def save_uploaded_pdf(upload_file, session_id: str) -> str:
    """Stream an UploadFile to /tmp/uploads/{session_id}_{filename} and return path."""
    upload_dir = "/tmp/uploads"
    os.makedirs(upload_dir, exist_ok=True)
    dest = os.path.join(upload_dir, f"{session_id}_{upload_file.filename}")
    with open(dest, "wb") as buffer:
        buffer.write(upload_file.file.read())
    return dest
```

- [ ] **Step 2: Verify the module imports**

```bash
.venv/bin/python -c "from app.services import rag_service; print('OK')"
```

Expected: `OK`. (Note: `app.routers.chat` and `app.routers.upload` still call the old signatures — they are fixed in Task 5, so the full app import test is deferred to Task 5.)

- [ ] **Step 3: Commit**

```bash
cd /Users/saiteja/ZCodeProject
git add backend/app/services/rag_service.py
git commit -m "feat: rag_service on fastembed + gemini with section-aware indexing"
```

---

### Task 5: Schemas, routers, and test updates

**Controller amendments (from Task 4 code review):**
1. Never-indexed sessions must not silently 200: in `rag_service.query_rag_chain`'s reload path, raise `ValueError(f"No document indexed for session {session_id}")` when the reloaded collection is empty (`vectordb.count() == 0`); in `chat.py`, map `ValueError` from the RAG call to HTTP 404 before the generic 500 handler; add a router-level test mocking `query_rag_chain` to raise `ValueError` and asserting 404.
2. Extract `def _collection_for(session_id): return f"session_{session_id.replace('-', '_')}"` in rag_service and use it in both build and query paths (naming drift would silently break reload).

**Files:**
- Modify: `backend/app/models/schemas.py`
- Modify: `backend/app/routers/models.py` (full rewrite)
- Modify: `backend/app/routers/chat.py`
- Modify: `backend/app/services/db_service.py` (type hint only)
- Modify: `backend/tests/test_chat.py`
- Modify: `backend/tests/test_history.py`

- [ ] **Step 1: Update `backend/app/models/schemas.py`**

Change the three source-related fields (leave everything else):

```python
class MessageOut(BaseModel):
    """One message as returned by GET /api/history/{session_id}."""

    id: UUID
    role: str
    content: str
    sources: list[dict]
    created_at: datetime

    # Allow building from SQLAlchemy objects directly (ORM mode)
    model_config = {"from_attributes": True}
```

```python
class ChatRequest(BaseModel):
    session_id: str
    query: str = Field(min_length=1)  # empty string → 422
    model_id: str | None = None  # Gemini model identifier
```

```python
class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    session_id: str
```

- [ ] **Step 2: Rewrite `backend/app/routers/models.py`**

Full new content:

```python
"""Endpoint for listing available LLM models.

Provides the frontend with the flat Gemini model list.
"""
from fastapi import APIRouter

from app.services.llm_factory import AVAILABLE_MODELS, get_default_model

router = APIRouter(prefix="/models", tags=["models"])


@router.get("/")
async def list_models():
    """List all available LLM models.

    Returns:
        {
            "models": [{"id", "name", "context_tokens", "description"}, ...],
            "default_model": "gemini-2.5-flash"
        }
    """
    return {
        "models": [
            {
                "id": model.id,
                "name": model.name,
                "context_tokens": model.context_tokens,
                "description": model.description,
            }
            for model in AVAILABLE_MODELS
        ],
        "default_model": get_default_model(),
    }
```

- [ ] **Step 3: Update `backend/app/routers/chat.py`**

Replace the RAG call inside `chat()`:

```python
    # 2. Run the RAG query (retrieves chunks + asks the LLM)
    try:
        result = rag_service.query_rag_chain(
            request.session_id,
            request.query,
            request.model_id,
        )
```

- [ ] **Step 4: Update the type hint in `backend/app/services/db_service.py`**

```python
async def save_message(
    db: AsyncSession,
    session_id: str,
    role: str,
    content: str,
    sources: list[dict] | None = None,
) -> Message:
```

(The `Message.sources` column is `JSONB` — it stores the new dict shape with no migration.)

- [ ] **Step 5: Update `backend/tests/test_chat.py`**

Replace the `fake_rag` line and the three source assertions in `test_chat_returns_answer_and_persists_messages`:

```python
    fake_rag = {
        "answer": "You get 24 paid leave days.",
        "sources": [{"page": 1, "section": "Leave Policy"}],
    }
```

```python
    # 1. Response is correct
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "You get 24 paid leave days."
    assert body["sources"] == [{"page": 1, "section": "Leave Policy"}]
    assert body["session_id"] == str(session.id)
```

```python
    assert messages[1]["sources"] == [{"page": 1, "section": "Leave Policy"}]
```

- [ ] **Step 6: Update `backend/tests/test_history.py`**

In `test_history_returns_messages_in_order`, replace the two `save_message` calls and the final assertion:

```python
        await db_service.save_message(db, str(session.id), "user", "What is RAG?", [])
        await db_service.save_message(
            db,
            str(session.id),
            "ai",
            "RAG is...",
            [{"page": 1, "section": "Introduction"}, {"page": 2, "section": "Skills"}],
        )
```

```python
    assert messages[1]["sources"] == [
        {"page": 1, "section": "Introduction"},
        {"page": 2, "section": "Skills"},
    ]
```

- [ ] **Step 7: Run the full backend suite**

```bash
cd /Users/saiteja/ZCodeProject/backend
docker compose -f /Users/saiteja/ZCodeProject/docker-compose.yml up -d postgres
.venv/bin/python -m pytest
```

Expected: all tests pass (test_llm_factory 6, test_document_processor 13, plus existing chat/history/upload tests). If postgres isn't running and Docker Desktop is closed, ask the user to start it.

- [ ] **Step 8: Commit**

```bash
cd /Users/saiteja/ZCodeProject
git add backend/app/models/schemas.py backend/app/routers/models.py backend/app/routers/chat.py backend/app/services/db_service.py backend/tests/test_chat.py backend/tests/test_history.py
git commit -m "feat: model-only API contract with page+section sources"
```

---

### Task 6: Frontend — flat model list, section-aware citations

**Files:**
- Modify: `frontend/src/types/index.ts` (full rewrite)
- Modify: `frontend/src/services/api.ts`
- Modify: `frontend/src/components/ChatPage.tsx`
- Modify: `frontend/src/components/CitationBadge.tsx` (full rewrite)
- Modify: `frontend/src/components/MessageList.tsx`

- [ ] **Step 1: Rewrite `frontend/src/types/index.ts`**

```typescript
// this represents a single source citation attached to an AI message
interface SourceRef {
    page: number;
    section: string;
}

// this represents a single message in the chat history
interface Message{
    id:string;
    role:'user'|'ai';
    content:string;
    sources:SourceRef[];
    created_at:string;
}

// the response from GET /api/history/{session_id}
interface ChatHistory {
    session_id: string;
    messages: Message[];
}
// the response from POST /api/upload
interface UploadResponse{
    session_id:string;
    filename:string;
    status: string;
}
// The response from POST /api/chat
interface ChatResponse {
    answer: string;
    sources: SourceRef[];
    session_id: string;
}

// The request body for POST /api/chat
interface ChatRequest {
    session_id: string;
    query: string;
    model_id?: string;
}

// LLM Model info
interface ModelInfo {
    id: string;
    name: string;
    context_tokens?: number;
    description: string;
}

// Response from GET /models/
interface ModelsResponse {
    models: ModelInfo[];
    default_model: string;
}

export type { Message, ChatHistory, ChatResponse, UploadResponse, ChatRequest, ModelInfo, ModelsResponse, SourceRef };
```

- [ ] **Step 2: Update `frontend/src/services/api.ts`**

Replace `sendChatMessage`:

```typescript
// send a chat message
export async function sendChatMessage(
    sessionId: string,
    query: string,
    modelId?: string
): Promise<ChatResponse> {
    const response = await api.post<ChatResponse>('/api/chat', {
        session_id: sessionId,
        query,
        model_id: modelId,
    });
    return response.data;
}
```

Also remove `ChatRequest` from the type import list at the top (it was imported but only used implicitly):

```typescript
import type { UploadResponse,ChatHistory,ChatResponse, ModelsResponse } from '../types';
```

- [ ] **Step 3: Update `frontend/src/components/ChatPage.tsx`**

3a. Replace the model state declarations (lines ~15-17):

```typescript
    const [models, setModels] = useState<ModelsResponse | null>(null);
    const [selectedModel, setSelectedModel] = useState<string>('gemini-2.5-flash');
```

3b. In `loadModels`, replace the two setter lines:

```typescript
                setModels(modelsData);
                setSelectedModel(modelsData.default_model);
```

3c. Replace the `availableModels` line:

```typescript
    // Available models from the flat list
    const availableModels = models?.models || [];
```

3d. In `handleSubmit`, replace the `sendChatMessage` call:

```typescript
            const response = await sendChatMessage(
                sessionId,
                query,
                selectedModel
            );
```

3e. Replace the whole `{/* Model Selection */}` block (the `{models && (...)}` JSX from `<div style={{ display: 'flex', gap: '1rem', marginBottom: '1rem' }}>` through its closing `</div>` before `<div style={{ display: 'flex', gap: '1rem' }}>`) with a single select:

```tsx
                {/* Model Selection */}
                {models && (
                    <div style={{ marginBottom: '1rem' }}>
                        <label style={{ fontSize: '0.875rem', color: '#6b7280', marginBottom: '0.25rem', display: 'block' }}>
                            Model
                        </label>
                        <select
                            value={selectedModel}
                            onChange={(e) => setSelectedModel(e.target.value)}
                            disabled={loading}
                            style={{
                                width: '100%',
                                padding: '8px 12px',
                                borderRadius: '6px',
                                border: '1px solid #d1d5db',
                                fontSize: '0.875rem',
                                backgroundColor: 'white',
                            }}
                        >
                            {availableModels.map((model) => (
                                <option key={model.id} value={model.id}>
                                    {model.name} {model.description && `- ${model.description}`}
                                </option>
                            ))}
                        </select>
                    </div>
                )}
```

- [ ] **Step 4: Rewrite `frontend/src/components/CitationBadge.tsx`**

```typescript
interface CitationBadgeProps {
    page: number;
    section: string;
}

export function CitationBadge({ page, section }: CitationBadgeProps) {
    return (
        <span
            style={{
                display: 'inline-block',
                fontSize: '11px',
                padding: '2px 6px',
                marginLeft: '4px',
                backgroundColor: '#e0e7ff',
                color: '#4338ca',
                borderRadius: '4px',
                border: '1px solid #c7d2fe',
            }}
            title={`Source: ${section}, page ${page}`}
        >
            p.{page} · {section}
        </span>
    );
}
```

- [ ] **Step 5: Update `frontend/src/components/MessageList.tsx`**

Replace the citations block:

```tsx
                        {/* Show citations for AI messages */}
                        {message.role === 'ai' && message.sources.length > 0 && (
                            <div style={{ marginTop: '4px', display: 'flex', gap: '4px' }}>
                                {message.sources.map((source) => (
                                    <CitationBadge
                                        key={`${source.page}-${source.section}`}
                                        page={source.page}
                                        section={source.section}
                                    />
                                ))}
                            </div>
                        )}
```

- [ ] **Step 6: Verify with a production build**

```bash
cd /Users/saiteja/ZCodeProject/frontend && npm run build
```

Expected: tsc passes with no type errors, vite build succeeds.

- [ ] **Step 7: Commit**

```bash
cd /Users/saiteja/ZCodeProject
git add frontend/src/types/index.ts frontend/src/services/api.ts frontend/src/components/ChatPage.tsx frontend/src/components/CitationBadge.tsx frontend/src/components/MessageList.tsx
git commit -m "feat: frontend on gemini model list with section citations"
```

---

### Task 7: Docker and env files

**Files:**
- Modify: `backend/Dockerfile` (full rewrite)
- Modify: `docker-compose.yml`
- Modify: `backend/.env.example` (full rewrite)
- Modify: `backend/.env` (key lines only — never print or commit this file)

- [ ] **Step 1: Rewrite `backend/Dockerfile`**

```dockerfile
# Python 3.11 slim image (master prompt requires 3.11+)
FROM python:3.11-slim

# Prevent Python from writing .pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install the dependencies (no torch — fastembed is ONNX-based)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the backend code
COPY . .

# uvicorn with --reload enables hot-reload when mounted code changes
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001", "--reload"]
```

- [ ] **Step 2: Edit `docker-compose.yml`**

- Delete the entire `ollama:` service block (image, container_name, ports, volumes, environment, restart)
- In the `backend:` service, delete `OLLAMA_BASE_URL` from `environment:` and delete the `ollama:` condition from `depends_on:` (keep the postgres condition)
- Delete `ollama_data` from the `volumes:` section at the bottom

The backend `environment:` block becomes:

```yaml
    environment: []
```

(or the `environment:` key can be removed entirely — `env_file: ./backend/.env` supplies everything, including `GEMINI_API_KEY`).

- [ ] **Step 3: Rewrite `backend/.env.example`**

```text
# ── Copy this file to .env and fill in real values ─────────────
# cp .env.example .env

# PostgreSQL — "postgres" is the Compose service name (not localhost)
DATABASE_URL=postgresql+asyncpg://teja:teja_pass@postgres:5432/doc_chat

# Gemini API — get a key at https://aistudio.google.com/apikey
GEMINI_API_KEY=

# Default Gemini model (options: gemini-2.5-flash, gemini-2.5-pro, gemini-2.5-flash-lite)
DEFAULT_LLM_MODEL=gemini-2.5-flash

# Local embedding model via fastembed (ONNX, no torch)
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5

# CORS — the Vite dev server origin
FRONTEND_ORIGIN=http://localhost:5173
```

- [ ] **Step 4: Update `backend/.env` (real secrets file)**

Using the Edit tool (never cat/echo this file): remove the `OLLAMA_BASE_URL` line, remove the `OPENAI_API_KEY` line, remove the `DEFAULT_LLM_PROVIDER` line, set `DEFAULT_LLM_MODEL=gemini-2.5-flash`, set `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, and add a new line `GEMINI_API_KEY=` (leave empty — the user pastes their key).

- [ ] **Step 5: Tell the user to paste their key**

Ask the user to put their Gemini API key into `GEMINI_API_KEY=` in `backend/.env` (or type `! nano backend/.env`). This blocks Task 9's E2E check.

- [ ] **Step 6: Commit**

```bash
cd /Users/saiteja/ZCodeProject
git add backend/Dockerfile docker-compose.yml backend/.env.example
git commit -m "chore: drop ollama/torch from docker stack, wire gemini env"
```

---

### Task 8: Rewrite the experiments notebook

**Files:**
- Rewrite: `backend/notebooks/rag_pipeline_experiments.ipynb`

One stage per cell; uses the real pipeline functions so the notebook teaches the production flow. Run with the `backend/.venv` kernel (registered in Task 1 via `ipykernel`).

- [ ] **Step 1: Replace the notebook with these cells (in order)**

Cell 1 (markdown):

```markdown
# RAG Pipeline Experiments

Learn the pipeline stage by stage: LOAD → CHUNK (sections) → EMBED → STORE → RETRIEVE → ANSWER.

Select the `backend/.venv` kernel. Requires `GEMINI_API_KEY` in `backend/.env`.
```

Cell 2 (code — setup):

```python
import sys
from pathlib import Path
from dotenv import load_dotenv

backend_dir = Path.cwd().parent          # .../backend
sys.path.insert(0, str(backend_dir))
load_dotenv(backend_dir / ".env")

import os
assert os.getenv("GEMINI_API_KEY"), "Add GEMINI_API_KEY to backend/.env"
print("setup OK —", backend_dir)
```

Cell 3 (code — LOAD):

```python
from langchain_community.document_loaders import PyPDFLoader

PDF_PATH = "/Users/saiteja/Library/Mobile Documents/com~apple~CloudDocs/Downloads/SriVenkataSivaSaiTejaTankala_Resume.pdf"

loader = PyPDFLoader(PDF_PATH)
pages = loader.load()
print(f"pages: {len(pages)}")
print(pages[0].page_content[:400])
```

Cell 4 (code — CHUNK):

```python
from app.services.document_processor import detect_sections

section_docs = detect_sections(pages)
print(f"section documents: {len(section_docs)}")
for doc in section_docs:
    print(f"  p.{doc.metadata['page']}  [{doc.metadata['section']}]  {len(doc.page_content)} chars")

print("\nsample section doc:\n", section_docs[0].page_content[:300])
```

Cell 5 (code — EMBED):

```python
from langchain_community.embeddings import FastEmbedEmbeddings

embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vector = embeddings.embed_query(section_docs[0].page_content[:500])
print(f"embedding dims: {len(vector)}")
print("first 5 values:", vector[:5])
```

Cell 6 (code — STORE):

```python
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(section_docs)
doc_name = Path(PDF_PATH).stem
for i, chunk in enumerate(chunks):
    chunk.metadata["chunk_index"] = i
    chunk.page_content = f"{doc_name} > {chunk.metadata['section']}\n\n{chunk.page_content}"
print(f"chunks: {len(chunks)}")

vectordb = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="rag_experiment",
    persist_directory="./chroma_db",
)
print("stored count:", vectordb._collection.count())
```

Cell 7 (code — RETRIEVE):

```python
QUESTION = "What is Teja's most recent work experience?"

results = vectordb.similarity_search_with_score(QUESTION, k=3)
for doc, score in results:
    print(f"score={score:.3f}  p.{doc.metadata['page']}  [{doc.metadata['section']}]")
    print(doc.page_content[:200], "\n---")
```

Cell 8 (code — ANSWER):

```python
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

retriever = vectordb.as_retriever(search_kwargs={"k": 3})

prompt = PromptTemplate.from_template(
    "Answer the question using ONLY the context below. "
    "If the answer is not in the context, say you don't know.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GEMINI_API_KEY"))
    | StrOutputParser()
)

print(chain.invoke(QUESTION))
```

Cell 9 (code — PLAYGROUND):

```python
# Experiment: change k and the question, see how retrieval and the answer change.
for k in (1, 3, 10):
    hits = vectordb.similarity_search(QUESTION, k=k)
    sections = [f"p.{h.metadata['page']}[{h.metadata['section']}]" for h in hits]
    print(f"k={k}: {sections}")
```

- [ ] **Step 2: Run the notebook end-to-end with the venv kernel**

In VS Code: kernel picker → `backend/.venv` → Run All. Expected: all cells execute; Cell 3 shows 1 page; Cell 8 prints a Gemini answer about the resume.

- [ ] **Step 3: Commit**

```bash
cd /Users/saiteja/ZCodeProject
git add backend/notebooks/rag_pipeline_experiments.ipynb
git commit -m "docs: rebuild RAG experiments notebook for gemini/fastembed pipeline"
```

---

### Task 9: End-to-end verification (user-assisted)

**Needs:** Docker Desktop running, `GEMINI_API_KEY` set in `backend/.env`.

- [ ] **Step 1: Fresh vector volume + full stack build**

```bash
cd /Users/saiteja/ZCodeProject
docker compose down -v   # old chroma vectors are from a different embedding model
docker compose up --build -d
```

Expected: postgres, backend, frontend all start; `docker compose ps` shows all healthy. First backend start downloads the fastembed model (~130 MB).

- [ ] **Step 2: API smoke checks**

```bash
curl -s localhost:8001/models
```

Expected JSON: 3 Gemini models + `"default_model": "gemini-2.5-flash"`.

```bash
curl -s -F "file=@/Users/saiteja/Library/Mobile Documents/com~apple~CloudDocs/Downloads/SriVenkataSivaSaiTejaTankala_Resume.pdf" localhost:8001/api/upload
```

Expected: `{"session_id": "...", "filename": "...", "status": "ready"}` (first call is slow — model download + indexing).

- [ ] **Step 3: Chat E2E**

```bash
curl -s -X POST localhost:8001/api/chat -H "Content-Type: application/json" \
  -d '{"session_id": "<SESSION_ID_FROM_STEP_2>", "query": "What are Teja strongest skills?"}'
```

Expected: an answer string + `sources: [{"page": 0, "section": "..."}]`.

- [ ] **Step 4: Frontend E2E**

Open `http://localhost:5173`, upload the resume, send a question. Expected: the model selector shows the 3 Gemini models; the answer shows citation badges like `p.0 · Experience`.

- [ ] **Step 5: Full test suite one more time**

```bash
cd /Users/saiteja/ZCodeProject/backend && .venv/bin/python -m pytest
```

Expected: all pass.

- [ ] **Step 6 (optional, user decision): reclaim Docker disk**

The old 26 GB `Docker.raw` still holds the removed ollama models and torch image. After verifying everything works: Docker Desktop → Troubleshoot → "Clean / Purge data" (wipes images/volumes), then `docker compose up --build -d` to rebuild the slim stack (~3–5 GB). Confirm with the user before doing anything destructive.

- [ ] **Step 7: Final commit (if anything is dirty)**

```bash
cd /Users/saiteja/ZCodeProject && git status
```

Commit any remaining changed files with an appropriate message.

---

## Self-review notes (completed during plan writing)

- **Spec coverage:** dependencies (T1), Gemini-only config/factory (T2), section metadata + prefix (T3), fastembed + model-only rag_service (T4), schemas/routers/sources shape (T5), frontend flat models + section citations (T6), Dockerfile torch removal + ollama service removal + env (T7), notebook stages (T8), E2E + optional Docker purge (T9). All spec sections have tasks.
- **Type consistency:** `get_default_model() -> str` used in T2/T4/T5; `create_llm(model_id, temperature)` used in T2/T4; `sources: list[dict]` consistent across schemas, db_service, rag_service, tests, and `SourceRef` in frontend; `ModelInfo` has no `provider` anywhere.
- **Known risk carried from spec:** if `langchain-fastembed` doesn't resolve, install `fastembed` directly and keep the same import path (T1 Step 2 note).
