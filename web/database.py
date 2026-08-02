"""Database engine and session management."""

from __future__ import annotations

from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from web.config import settings
from web.models import Base

connect_args = {}
if settings.database_url.startswith("sqlite"):
    # FastAPI serves requests from a threadpool, so a SQLite connection can be
    # touched by a different thread than the one that created it.
    connect_args["check_same_thread"] = False

engine = create_engine(settings.database_url, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@event.listens_for(Engine, "connect")
def _configure_sqlite(dbapi_connection, connection_record):  # noqa: ANN001
    """Turn on SQLite foreign keys and WAL.

    Foreign keys are OFF by default in SQLite, which would let the audit log keep
    rows pointing at deleted users. WAL lets readers continue during a write,
    which matters because inference holds a request open for a second or more.
    """
    if not settings.database_url.startswith("sqlite"):
        return
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.close()


def init_database() -> None:
    settings.ensure_directories()
    Base.metadata.create_all(bind=engine)


def get_session() -> Iterator[Session]:
    """FastAPI dependency yielding a session that always gets closed."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
