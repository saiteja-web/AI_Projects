"""Safe formatting for Agentic RAG exception diagnostics."""

import re
import traceback
from collections.abc import Mapping
from typing import Any

from sqlalchemy.engine import make_url

from app.core.config import settings

_PRIVATE_TEXT_FIELDS = {
    "original_query",
    "standalone_query",
    "retrieval_query",
    "answer",
    "text",
    "synthesis_text",
    "content",
    "chat_history",
    "retrieved_chunks",
    "relevant_chunks",
    "answer_evidence",
}


def _private_values(value: Any, key: str = "", inside_private: bool = False) -> set[str]:
    private = inside_private or key in _PRIVATE_TEXT_FIELDS
    found: set[str] = set()
    if isinstance(value, str):
        if private and len(value) >= 4:
            found.add(value)
    elif isinstance(value, Mapping):
        for child_key, child in value.items():
            found.update(_private_values(child, str(child_key), private))
    elif isinstance(value, (list, tuple)):
        for child in value:
            found.update(_private_values(child, key, private))
    return found


def safe_exception_traceback(exc: BaseException, state: Mapping[str, Any] | None = None) -> str:
    """Return the complete traceback with known secrets and user text redacted.

    Traceback frames are retained, but frame locals are never captured. Query,
    conversation, answer, and chunk strings from graph state are scrubbed from
    exception messages before they reach application logs.
    """
    rendered = "".join(
        traceback.format_exception(type(exc), exc, exc.__traceback__, chain=True)
    )
    private_values = set()
    if state is not None:
        private_values.update(_private_values(state))
    for secret in (settings.gemini_api_key, settings.langsmith_api_key):
        if secret:
            private_values.add(secret)
    try:
        password = make_url(settings.database_url).password
    except Exception:
        password = None
    if password:
        private_values.add(password)

    for value in sorted(private_values, key=len, reverse=True):
        rendered = rendered.replace(value, "[REDACTED]")
    rendered = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_API_KEY]", rendered)
    rendered = re.sub(
        r"(?i)(api[_-]?key\s*[=:]\s*)[^\s,;]+", r"\1[REDACTED]", rendered
    )
    rendered = re.sub(
        r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+",
        r"\1[REDACTED]",
        rendered,
    )
    rendered = re.sub(
        r"input_value=(?:'[^']*'|\"[^\"]*\"|[^,\s]+)",
        "input_value=[REDACTED]",
        rendered,
    )
    return rendered
