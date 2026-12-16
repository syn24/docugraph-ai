import hashlib
import uuid
from datetime import timedelta

import pytest
from sqlalchemy import text

from docugraph.database import create_db_engine, create_schema
from docugraph.ingestion.documents import (
    DocumentNotFoundError,
    DocumentStore,
    DuplicateDocumentError,
    ImportStatus,
    InvalidStatusTransitionError,
    sha256_file,
)

PDF_BYTES = b"%PDF-1.7 test content"


@pytest.fixture
def db_url(tmp_path):
    return f"sqlite:///{(tmp_path / 'db' / 'docugraph.sqlite3').as_posix()}"


@pytest.fixture
def store(db_url):
    engine = create_db_engine(db_url)
    create_schema(engine)
    yield DocumentStore(engine)
    engine.dispose()


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "manual.pdf"
    path.write_bytes(PDF_BYTES)
    return path


def test_sha256_file_matches_hashlib(pdf):
    assert sha256_file(pdf, chunk_size=4) == hashlib.sha256(PDF_BYTES).hexdigest()


def test_register_creates_pending_document(store, pdf):
    record = store.register(pdf)

    assert uuid.UUID(record.id).version == 4
    assert record.filename == "manual.pdf"
    assert record.sha256 == hashlib.sha256(PDF_BYTES).hexdigest()
    assert record.size_bytes == len(PDF_BYTES)
    assert record.status == ImportStatus.PENDING
    assert record.error_message is None


def test_document_id_and_status_survive_reopening_the_database(db_url, store, pdf):
    record = store.register(pdf)
    store.set_status(record.id, ImportStatus.PROCESSING)

    engine = create_db_engine(db_url)
    reopened = DocumentStore(engine).get(record.id)
    engine.dispose()

    assert (reopened.id, reopened.sha256, reopened.status) == (
        record.id,
        record.sha256,
        ImportStatus.PROCESSING,
    )


def test_timestamps_read_back_from_the_database_are_utc(store, pdf):
    record = store.register(pdf)

    stored = store.get(record.id)

    assert stored.created_at == record.created_at
    assert stored.created_at.utcoffset() == timedelta(0)
    assert stored.model_dump(mode="json")["updated_at"].endswith("Z")


def test_same_content_under_another_name_is_a_duplicate(store, pdf, tmp_path):
    original = store.register(pdf)
    copy = tmp_path / "renamed copy.pdf"
    copy.write_bytes(PDF_BYTES)

    with pytest.raises(DuplicateDocumentError) as error:
        store.register(copy)

    assert error.value.existing.id == original.id
    assert len(store.list_documents()) == 1


def test_successful_import_lifecycle_and_status_filter(store, pdf, tmp_path):
    other = tmp_path / "other.pdf"
    other.write_bytes(b"%PDF-1.7 other content")
    done = store.register(pdf)
    waiting = store.register(other)

    store.set_status(done.id, ImportStatus.PROCESSING)
    store.set_status(done.id, ImportStatus.COMPLETED)

    assert [d.id for d in store.list_documents(ImportStatus.COMPLETED)] == [done.id]
    assert [d.id for d in store.list_documents(ImportStatus.PENDING)] == [waiting.id]


def test_failed_import_keeps_error_and_can_be_retried(store, pdf):
    record = store.register(pdf)
    store.set_status(record.id, ImportStatus.PROCESSING)

    failed = store.set_status(record.id, ImportStatus.FAILED, "Docling conversion failed")
    retried = store.set_status(record.id, ImportStatus.PROCESSING)

    assert failed.error_message == "Docling conversion failed"
    assert retried.error_message is None


@pytest.mark.parametrize(
    ("path", "target"),
    [
        ([], ImportStatus.COMPLETED),
        ([ImportStatus.PROCESSING, ImportStatus.COMPLETED], ImportStatus.PROCESSING),
        ([], ImportStatus.PENDING),
    ],
)
def test_invalid_transitions_are_rejected_and_leave_status_unchanged(store, pdf, path, target):
    record = store.register(pdf)
    for status in path:
        store.set_status(record.id, status)
    before = store.get(record.id).status

    with pytest.raises(InvalidStatusTransitionError):
        store.set_status(record.id, target)

    assert store.get(record.id).status == before


@pytest.mark.parametrize(
    ("status", "message"),
    [(ImportStatus.FAILED, None), (ImportStatus.PROCESSING, "unexpected message")],
)
def test_error_message_only_with_failed(store, pdf, status, message):
    record = store.register(pdf)

    with pytest.raises(ValueError, match="error message"):
        store.set_status(record.id, status, message)


def test_unknown_document_raises(store):
    with pytest.raises(DocumentNotFoundError):
        store.get("missing")
    with pytest.raises(DocumentNotFoundError):
        store.set_status("missing", ImportStatus.PROCESSING)


def test_sqlite_engine_creates_folder_and_enforces_foreign_keys(db_url, tmp_path):
    engine = create_db_engine(db_url)
    with engine.connect() as connection:
        foreign_keys = connection.execute(text("PRAGMA foreign_keys")).scalar_one()
        journal_mode = connection.execute(text("PRAGMA journal_mode")).scalar_one()
    engine.dispose()

    assert (tmp_path / "db").is_dir()
    assert (foreign_keys, journal_mode) == (1, "wal")
