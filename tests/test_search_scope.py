import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument
from helpers import FakeModel, prov, word_tokenizer
from qdrant_client import QdrantClient

from docugraph.database import create_db_engine, create_schema
from docugraph.embeddings import Embedder
from docugraph.ingestion.chunking import chunk_document
from docugraph.ingestion.documents import DocumentStore, ImportStatus
from docugraph.ingestion.pipeline import Importer
from docugraph.ingestion.storage import FileStore
from docugraph.retrieval.scope import SearchScope, search_scope
from docugraph.vector_store import ChunkIndex

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect:UserWarning")


class AxisModel(FakeModel):
    """Embeds a text onto the axis named by its first word, so the nearest chunk is known."""

    AXES = {"alpha": 0, "beta": 1, "gamma": 2, "delta": 3}

    def encode(self, sentences, **kwargs):
        vectors = []
        for sentence in sentences:
            word = sentence.removeprefix("passage: ").split()[0].lower()
            vectors.append([1.0 if i == self.AXES.get(word, 3) else 0.0 for i in range(4)])
        return vectors


def extraction(word: str) -> DoclingDocument:
    document = DoclingDocument(name=word)
    document.add_text(label=DocItemLabel.TEXT, text=f"{word} passage of the manual", prov=prov(7))
    return document


@pytest.fixture
def documents(tmp_path):
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'docugraph.sqlite3').as_posix()}")
    create_schema(engine)
    yield DocumentStore(engine)
    engine.dispose()


@pytest.fixture
def client():
    client = QdrantClient(":memory:")
    yield client
    client.close()


@pytest.fixture
def embedder():
    return Embedder(AxisModel(), model_name="test-model", passage_prefix="passage: ")


@pytest.fixture
def index(client, embedder):
    index = ChunkIndex(client, "chunks")
    index.ensure_collection(embedder.config)
    return index


def register(documents, tmp_path, name: str, status: ImportStatus | None = None):
    path = tmp_path / f"{name}.pdf"
    path.write_bytes(f"%PDF-1.7 {name}".encode())
    record = documents.register(path)
    if status in (ImportStatus.PROCESSING, ImportStatus.COMPLETED, ImportStatus.FAILED):
        documents.set_status(record.id, ImportStatus.PROCESSING)
    if status == ImportStatus.COMPLETED:
        documents.set_status(record.id, ImportStatus.COMPLETED)
    if status == ImportStatus.FAILED:
        documents.set_status(record.id, ImportStatus.FAILED, "ExtractionError: test")
    return record


def write_points(index, embedder, document_id: str, word: str) -> None:
    chunks = chunk_document(document_id, extraction(word), word_tokenizer(), 40)
    index.index_chunks(document_id, chunks, embedder.embed_passages([c.text for c in chunks]))


def query(embedder, word: str) -> list[float]:
    return embedder.embed_passages([word])[0]


def test_scope_contains_only_completed_documents(documents, tmp_path):
    done = register(documents, tmp_path, "done", ImportStatus.COMPLETED)
    register(documents, tmp_path, "pending")
    register(documents, tmp_path, "running", ImportStatus.PROCESSING)
    register(documents, tmp_path, "broken", ImportStatus.FAILED)

    scope = search_scope(documents)

    assert scope.document_ids == [done.id]
    assert scope.not_searchable == []


def test_requested_documents_narrow_the_scope_and_unreleased_ones_are_reported(documents, tmp_path):
    first = register(documents, tmp_path, "first", ImportStatus.COMPLETED)
    register(documents, tmp_path, "second", ImportStatus.COMPLETED)
    running = register(documents, tmp_path, "running", ImportStatus.PROCESSING)
    unknown = "00000000-0000-4000-8000-000000000000"

    scope = search_scope(documents, requested=[first.id, running.id, unknown])

    assert scope.document_ids == [first.id]
    assert scope.not_searchable == sorted([running.id, unknown])


def test_points_of_unfinished_or_failed_imports_are_never_returned(
    documents, index, embedder, tmp_path
):
    # Points can exist for every status, e.g. when the cleanup after a failure did not reach
    # Qdrant or the process crashed before recovery.
    done = register(documents, tmp_path, "done", ImportStatus.COMPLETED)
    for word, status in [
        ("alpha", None),
        ("beta", ImportStatus.PROCESSING),
        ("gamma", ImportStatus.FAILED),
    ]:
        record = register(documents, tmp_path, word, status)
        write_points(index, embedder, record.id, word)
    write_points(index, embedder, done.id, "delta")

    scope = search_scope(documents)
    for word in ["alpha", "beta", "gamma", "delta"]:
        hits = index.search(query(embedder, word), scope, limit=10)
        assert {hit.chunk.document_id for hit in hits} == {done.id}, word


def test_empty_scope_returns_nothing_instead_of_searching_everything(index, embedder):
    write_points(index, embedder, "6f1c2a7e-0d4b-4c39-9a51-3e8f5b2d7c10", "alpha")

    assert index.search(query(embedder, "alpha"), SearchScope(document_ids=[]), limit=5) == []


def test_search_returns_chunks_with_source_metadata(documents, index, embedder, tmp_path):
    done = register(documents, tmp_path, "done", ImportStatus.COMPLETED)
    write_points(index, embedder, done.id, "alpha")

    [hit] = index.search(query(embedder, "alpha"), search_scope(documents), limit=5)

    assert hit.chunk.document_id == done.id
    assert hit.chunk.text == "alpha passage of the manual"
    assert hit.chunk.pages == [7]
    assert hit.chunk.sources[0].page_no == 7
    assert hit.score == pytest.approx(1.0)


def test_points_of_an_import_interrupted_after_indexing_stay_hidden_until_retried(
    documents, index, embedder, tmp_path, monkeypatch
):
    pdf = tmp_path / "manual.pdf"
    pdf.write_bytes(b"%PDF-1.7 manual")
    files = FileStore(tmp_path / "documents")
    importer = Importer(
        documents, files, index, lambda _pdf: extraction("alpha"), embedder, word_tokenizer(), 40
    )
    # All points are written, then the final status update fails (e.g. database locked):
    # the document stays PROCESSING with its points in Qdrant.
    set_status = documents.set_status

    def fail_on_completed(document_id, status, error_message=None):
        if status == ImportStatus.COMPLETED:
            raise RuntimeError("database locked")
        return set_status(document_id, status, error_message)

    monkeypatch.setattr(documents, "set_status", fail_on_completed)
    with pytest.raises(RuntimeError):
        importer.import_file(pdf)
    monkeypatch.setattr(documents, "set_status", set_status)
    [record] = documents.list_documents()

    assert record.status == ImportStatus.PROCESSING
    assert index.count(record.id) > 0, "leftover points exist"
    assert index.search(query(embedder, "alpha"), search_scope(documents), limit=5) == []

    importer.recover_interrupted()
    retried = importer.import_file(pdf)

    assert retried.document.status == ImportStatus.COMPLETED
    hits = index.search(query(embedder, "alpha"), search_scope(documents), limit=5)
    assert [hit.chunk.document_id for hit in hits] == [record.id]
