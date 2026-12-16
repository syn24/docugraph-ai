import shutil
import subprocess
import uuid
from pathlib import Path

import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument

from docugraph.config import Settings
from docugraph.database import create_db_engine, create_schema
from docugraph.ingestion.documents import DocumentStore
from docugraph.ingestion.storage import FileStore, StoredFileMismatchError

REPO_ROOT = Path(__file__).resolve().parents[1]
PDF_BYTES = b"%PDF-1.7 test content"


@pytest.fixture
def documents(tmp_path):
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'docugraph.sqlite3').as_posix()}")
    create_schema(engine)
    yield DocumentStore(engine)
    engine.dispose()


@pytest.fixture
def files(tmp_path):
    return FileStore(tmp_path / "documents")


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "upload" / "manual.pdf"
    path.parent.mkdir()
    path.write_bytes(PDF_BYTES)
    return path


def make_extraction() -> DoclingDocument:
    document = DoclingDocument(name="manual")
    document.add_heading(text="Specifications")
    document.add_text(label=DocItemLabel.TEXT, text="Storage temperature: -20 °C – 45 °C")
    return document


def test_original_is_stored_under_the_document_id(documents, files, pdf):
    record = documents.register(pdf)

    stored = files.save_original(record, pdf)

    assert stored == files.root / record.id / "original.pdf"
    assert stored.read_bytes() == PDF_BYTES
    assert pdf.exists(), "the uploaded source must not be moved or deleted"


def test_original_that_does_not_match_the_registered_hash_is_rejected(documents, files, pdf):
    record = documents.register(pdf)
    pdf.write_bytes(b"%PDF-1.7 changed after registration")

    with pytest.raises(StoredFileMismatchError):
        files.save_original(record, pdf)

    assert not files.original_path(record.id).exists()
    assert list(files.document_dir(record.id).iterdir()) == [], "no temporary file left behind"


def test_extraction_round_trip_preserves_the_docling_document(files):
    document_id = str(uuid.uuid4())
    extraction = make_extraction()

    files.save_extraction(document_id, extraction)

    assert files.has_extraction(document_id)
    assert files.load_extraction(document_id) == extraction


def test_extraction_survives_a_new_store_instance(files):
    document_id = str(uuid.uuid4())
    files.save_extraction(document_id, make_extraction())

    reopened = FileStore(files.root)

    assert reopened.load_extraction(document_id).texts[1].text.startswith("Storage temperature")


def test_failed_write_keeps_the_previous_extraction(files, monkeypatch):
    document_id = str(uuid.uuid4())
    files.save_extraction(document_id, make_extraction())
    previous = files.extraction_path(document_id).read_bytes()

    def fail(*_args, **_kwargs):
        raise RuntimeError("serialization failed")

    monkeypatch.setattr(DoclingDocument, "model_dump_json", fail)
    with pytest.raises(RuntimeError):
        files.save_extraction(document_id, DoclingDocument(name="replacement"))

    assert files.extraction_path(document_id).read_bytes() == previous
    assert [p.name for p in files.document_dir(document_id).iterdir()] == ["extraction.json"]


def test_missing_extraction(files):
    document_id = str(uuid.uuid4())

    assert not files.has_extraction(document_id)
    with pytest.raises(FileNotFoundError):
        files.load_extraction(document_id)


def test_delete_removes_all_files_of_one_document_only(documents, files, pdf, tmp_path):
    record = documents.register(pdf)
    files.save_original(record, pdf)
    files.save_extraction(record.id, make_extraction())
    other_id = str(uuid.uuid4())
    files.save_extraction(other_id, make_extraction())

    files.delete(record.id)
    files.delete(record.id)  # repeated delete is not an error

    assert not files.document_dir(record.id).exists()
    assert files.has_extraction(other_id)


@pytest.mark.parametrize("bad_id", ["../outside", "..", "not-a-uuid", ""])
def test_ids_that_are_not_uuids_are_rejected(files, bad_id):
    with pytest.raises(ValueError):
        files.document_dir(bad_id)


def test_default_documents_dir_is_inside_the_data_dir():
    settings = Settings(_env_file=None, data_dir=Path("local-data"))

    assert settings.documents_dir == Path("local-data") / "documents"


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_default_storage_location_is_not_versioned():
    stored_file = Settings(_env_file=None).documents_dir / str(uuid.uuid4()) / "original.pdf"
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", stored_file.as_posix()],
        cwd=REPO_ROOT,
        check=False,
    )
    if result.returncode == 128:
        pytest.skip("not a git working tree")

    assert result.returncode == 0, f"{stored_file} would be versioned"
