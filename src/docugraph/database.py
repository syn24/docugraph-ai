"""Database engine setup. SQLite by default; other SQLAlchemy URLs (e.g. PostgreSQL) also work."""

from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Base class for all ORM models."""


def create_db_engine(url: str) -> Engine:
    """Create an engine; for SQLite files, create the parent folder and set connection pragmas."""
    parsed = make_url(url)
    engine = create_engine(url)
    if parsed.get_backend_name() == "sqlite":
        if parsed.database and parsed.database != ":memory:":
            Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
        event.listen(engine, "connect", _set_sqlite_pragmas)
    return engine


def create_schema(engine: Engine) -> None:
    """Create missing tables. Schema migrations (Alembic) follow once the schema changes."""
    # Import registers the models with Base.metadata.
    from docugraph.ingestion import documents  # noqa: F401

    Base.metadata.create_all(engine)


def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    # SQLite does not enforce foreign keys unless asked to, per connection.
    cursor.execute("PRAGMA foreign_keys=ON")
    # WAL lets readers (API) continue while an import writes.
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.close()
