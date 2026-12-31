"""Focused SQLAlchemy metadata/relationship checks for the existing schema."""

from sqlalchemy.orm import configure_mappers

from app.core.database import Base
from app.models import agentic_request, db_models


def test_session_and_message_are_the_only_conversation_models():
    configure_mappers()

    assert "sessions" in Base.metadata.tables
    assert "messages" in Base.metadata.tables
    assert not hasattr(db_models, "User")
    assert set(Base.metadata.tables["sessions"].columns.keys()) == {
        "id", "filename", "created_at"
    }
    assert next(iter(Base.metadata.tables["messages"].c.session_id.foreign_keys)).target_fullname == "sessions.id"


def test_agentic_request_references_existing_session_and_message_rows():
    table = agentic_request.AgenticRequest.__table__
    assert next(iter(table.c.session_id.foreign_keys)).target_fullname == "sessions.id"
    assert {
        foreign_key.target_fullname for foreign_key in table.c.user_message_id.foreign_keys
    } == {"messages.id"}
    assert {
        foreign_key.target_fullname for foreign_key in table.c.assistant_message_id.foreign_keys
    } == {"messages.id"}
