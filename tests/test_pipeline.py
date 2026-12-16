from pathlib import Path
from types import SimpleNamespace

import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument
from helpers import FakeModel, prov, word_tokenizer
from qdrant_client import QdrantClient

from docugraph.config import Settings
from docugraph.database import create_db_engine, create_schema
from docugraph.embeddings import Embedder
from docugraph.ingestion.chunking import chunk_document, load_tokenizer
from docugraph.ingestion.documents import DocumentStore, ImportStatus
from docugraph.ingestion.extraction import (
    DoclingExtractor,
    ExtractionError,
    check_conversion,
    pipeline_options,
)
from docugraph.ingestion.pipeline import INTERRUPTED_MESSAGE, Importer
from docugraph.ingestion.storage import FileStore
from docugraph.vector_store import ChunkIndex

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect:UserWarning")

MANUAL = Path("data/manuals/BN81-22481A-01_WEB_G55T_EU_ENG_221130.0.pdf")


def manual_extraction(paragraphs: int = 6) -> DoclingDocument:
    document = DoclingDocument(name="manual")
    document.add_heading(text="Troubleshooting", prov=prov(32))
    for i in range(paragraphs):
        document.add_text(
            label=DocItemLabel.TEXT,
            text=f"Symptom {i}: the screen stays blank. Remedy {i}: check the cable.",
            prov=prov(32 + i % 2),
        )
    return document


class FakeExtractor:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result = result or manual_extraction()
        self.error = error
        self.calls: list[Path] = []

    def __call__(self, pdf: Path) -> DoclingDocument:
        self.calls.append(pdf)
        if self.error:
            raise self.error
        return self.result


class FailingEmbedder(Embedder):
    def embed_passages(self, texts, batch_size=16):
        raise RuntimeError("model crashed")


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
def client():
    client = QdrantClient(":memory:")
    yield client
    client.close()


@pytest.fixture
def index(client):
    return ChunkIndex(client, "chunks", batch_size=2)


@pytest.fixture
def embedder():
    return Embedder(FakeModel(), model_name="test-model", passage_prefix="passage: ")


@pytest.fixture
def make_importer(documents, files, index, embedder):
    def make(extract=None, embedder=embedder, index=index):
        return Importer(
            documents,
            files,
            index,
            extract or FakeExtractor(),
            embedder,
            word_tokenizer(),
            chunk_max_tokens=24,
        )

    return make


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "upload" / "manual.pdf"
    path.parent.mkdir()
    path.write_bytes(b"%PDF-1.7 manual")
    return path


def test_successful_import_indexes_all_chunks_and_completes(make_importer, index, files, pdf):
    result = make_importer().import_file(pdf)

    assert result.document.status == ImportStatus.COMPLETED
    assert result.document.error_message is None
    assert not result.duplicate
    assert result.chunk_count > 1
    assert index.count(result.document.id) == result.chunk_count
    assert files.original_path(result.document.id).read_bytes() == pdf.read_bytes()
    assert files.has_extraction(result.document.id)


def test_second_import_of_the_same_content_creates_no_duplicates(
    make_importer, documents, index, pdf, tmp_path
):
    extractor = FakeExtractor()
    importer = make_importer(extract=extractor)
    first = importer.import_file(pdf)
    renamed = tmp_path / "copy of manual.pdf"
    renamed.write_bytes(pdf.read_bytes())

    second = importer.import_file(renamed)

    assert second.duplicate
    assert second.document.id == first.document.id
    assert len(extractor.calls) == 1
    assert len(documents.list_documents()) == 1
    assert index.count() == first.chunk_count


def test_extraction_failure_marks_the_import_failed(make_importer, index, files, pdf):
    importer = make_importer(extract=FakeExtractor(error=ExtractionError("status FAILURE")))

    result = importer.import_file(pdf)

    assert result.document.status == ImportStatus.FAILED
    assert result.document.error_message == "ExtractionError: status FAILURE"
    assert not files.has_extraction(result.document.id)
    assert index.count(result.document.id) == 0


def test_document_without_text_fails(make_importer, pdf):
    importer = make_importer(extract=FakeExtractor(result=DoclingDocument(name="scan")))

    result = importer.import_file(pdf)

    assert result.document.status == ImportStatus.FAILED
    assert result.document.error_message.startswith("EmptyDocumentError")


def test_partial_indexing_is_removed_when_qdrant_fails_midway(
    make_importer, client, index, pdf, monkeypatch
):
    upsert = client.upsert
    calls = []

    def fail_on_second_batch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ConnectionError("Qdrant went away")
        return upsert(*args, **kwargs)

    monkeypatch.setattr(client, "upsert", fail_on_second_batch)

    result = make_importer().import_file(pdf)

    assert len(calls) == 2, "the first batch was written before the failure"
    assert result.document.status == ImportStatus.FAILED
    assert "ConnectionError: Qdrant went away" in result.document.error_message
    assert index.count(result.document.id) == 0


def test_failed_import_is_retried_and_reuses_the_stored_extraction(
    make_importer, embedder, index, pdf
):
    extractor = FakeExtractor()
    broken = FailingEmbedder(FakeModel(), "test-model", "passage: ")
    failed = make_importer(extract=extractor, embedder=broken).import_file(pdf)
    assert failed.document.status == ImportStatus.FAILED

    retried = make_importer(extract=extractor).import_file(pdf)

    assert retried.document.id == failed.document.id
    assert retried.document.status == ImportStatus.COMPLETED
    assert not retried.duplicate
    assert len(extractor.calls) == 1, "the retry must not run Docling again"
    assert index.count(retried.document.id) == retried.chunk_count


def test_import_in_progress_is_not_started_twice(make_importer, documents, pdf):
    record = documents.register(pdf)
    documents.set_status(record.id, ImportStatus.PROCESSING)
    extractor = FakeExtractor()

    result = make_importer(extract=extractor).import_file(pdf)

    assert result.duplicate
    assert result.document.status == ImportStatus.PROCESSING
    assert extractor.calls == []


def test_recover_interrupted_fails_stale_imports_and_removes_their_vectors(
    make_importer, documents, index, embedder, pdf, tmp_path
):
    importer = make_importer()
    completed = importer.import_file(pdf).document
    other = tmp_path / "other.pdf"
    other.write_bytes(b"%PDF-1.7 other")
    stale = documents.register(other)
    documents.set_status(stale.id, ImportStatus.PROCESSING)
    # Simulate a crash after some points of the stale import were written.
    chunks = chunk_document(stale.id, manual_extraction(), word_tokenizer(), 24)
    index.index_chunks(stale.id, chunks, embedder.embed_passages([c.text for c in chunks]))
    pending_file = tmp_path / "pending.pdf"
    pending_file.write_bytes(b"%PDF-1.7 pending")
    pending = documents.register(pending_file)

    recovered = importer.recover_interrupted()

    assert {r.id for r in recovered} == {stale.id, pending.id}
    assert all(r.status == ImportStatus.FAILED for r in recovered)
    assert all(r.error_message == INTERRUPTED_MESSAGE for r in recovered)
    assert index.count(stale.id) == 0
    assert documents.get(completed.id).status == ImportStatus.COMPLETED
    assert index.count(completed.id) > 0


def test_check_conversion_accepts_only_full_success():
    check_conversion(SimpleNamespace(status=SimpleNamespace(name="SUCCESS"), errors=[]))

    for status in ["PARTIAL_SUCCESS", "FAILURE"]:
        result = SimpleNamespace(
            status=SimpleNamespace(name=status),
            errors=[SimpleNamespace(error_message="page 3 failed")],
        )
        with pytest.raises(ExtractionError, match=f"{status}: page 3 failed"):
            check_conversion(result)


def test_extractor_reports_a_missing_models_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        DoclingExtractor(tmp_path / "missing")


def test_docling_runs_on_the_cpu_with_local_models_and_no_ocr(tmp_path):
    # Docling's default device "auto" would take the GPU with a CUDA build of Torch.
    from docling.datamodel.accelerator_options import AcceleratorDevice
    from docling.datamodel.base_models import InputFormat

    options = pipeline_options(tmp_path)
    assert options.accelerator_options.device == AcceleratorDevice.CPU
    assert Path(options.artifacts_path) == tmp_path
    assert not options.do_ocr
    assert options.do_table_structure

    extractor = DoclingExtractor(tmp_path)  # models load on the first conversion
    used = extractor._converter.format_to_options[InputFormat.PDF].pipeline_options
    assert used.accelerator_options.device == AcceleratorDevice.CPU


@pytest.mark.integration
def test_real_import_of_the_manual_survives_restart_without_duplicates(tmp_path):
    settings = Settings()
    required = [MANUAL, settings.docling_models_path, settings.embedding_model_path]
    if missing := [str(p) for p in required if not p.exists()]:
        pytest.skip(f"missing local inputs: {missing}")
    db_url = f"sqlite:///{(tmp_path / 'docugraph.sqlite3').as_posix()}"
    collection = f"test-{tmp_path.name}"
    client = QdrantClient(url=settings.qdrant_url)

    def importer() -> tuple[Importer, object]:
        engine = create_db_engine(db_url)
        create_schema(engine)
        return Importer(
            DocumentStore(engine),
            FileStore(tmp_path / "documents"),
            ChunkIndex(client, collection),
            DoclingExtractor(settings.docling_models_path),
            Embedder.load(settings.embedding_model_path, settings.embedding_passage_prefix),
            load_tokenizer(settings.embedding_model_path),
            settings.chunk_max_tokens,
        ), engine

    try:
        first_importer, engine = importer()
        first = first_importer.import_file(MANUAL)
        engine.dispose()
        assert first.document.status == ImportStatus.COMPLETED, first.document.error_message

        second_importer, engine = importer()  # a fresh process: new engine and clients
        second = second_importer.import_file(MANUAL)
        engine.dispose()

        assert second.duplicate
        assert second.document.id == first.document.id
        assert ChunkIndex(client, collection).count() == first.chunk_count
    finally:
        if client.collection_exists(collection):
            client.delete_collection(collection)
        client.close()
