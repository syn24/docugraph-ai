# 0001: SQLite with SQLAlchemy for Document Metadata

Status: accepted (2026-10-02)

## Context

DocuGraph AI needs to store document metadata and import status: stable document IDs, file
hashes for duplicate detection, and a status that releases only completed imports for search.
Vectors live in Qdrant; this database holds only a few tables and at most thousands of rows.

The application runs locally for a single user. User management, multi-tenancy and cloud
operation are out of scope. Setup should stay simple for anyone who clones the repository.

## Options

1. **SQLite with Python's `sqlite3` module.** No extra dependency, but hand-written SQL ties the
   code to SQLite; moving to another database means rewriting the data access.
2. **SQLite with SQLAlchemy.** File-based database without a server, full ACID transactions,
   and the standard Python database toolkit. Another database is mostly a different URL.
3. **PostgreSQL in Docker Compose.** The usual choice for multi-user server applications, but
   adds a second service, credentials, backups and more failure points without a functional
   benefit for a single local user.

## Decision

Use SQLite through SQLAlchemy 2 (ORM). All database access goes through `DocumentStore`
(`docugraph.ingestion.documents`), which returns Pydantic records, so the rest of the code does
not depend on SQLAlchemy or on the database engine. The database URL is a setting
(`DOCUGRAPH_DATABASE_URL`). SQLite connections enable foreign keys and WAL mode, so the API can
read while an import writes.

## Consequences

- No database server to install or run; the database is one file under `data/` (not versioned).
- Moving to PostgreSQL requires a driver, a URL change and a test run against PostgreSQL, not a
  rewrite.
- SQLite allows one writer at a time. This fits one local user with sequential imports.
- SQLite does not store time zones: timestamps are written in UTC and read back without a zone.
- The import status is stored as text; valid values and transitions are enforced in the code.
- Tables are created from the models (`create_schema`). Introduce Alembic migrations with the
  first schema change after real data exists.

Revisit when the application needs several concurrent users, several API instances, network
access to the database or a server deployment.
