import logging
import uuid

import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument
from helpers import FakeModel, prov, word_tokenizer
from pydantic import ValidationError
from qdrant_client import QdrantClient

from docugraph.config import Settings
from docugraph.database import create_db_engine, create_schema
from docugraph.embeddings import Embedder
from docugraph.ingestion.chunking import chunk_document
from docugraph.ingestion.documents import DocumentStore, ImportStatus
from docugraph.retrieval.dense import DenseRetriever, RetrievalRequest
from docugraph.retrieval.hybrid import HybridRetriever
from docugraph.services import build_retriever
from docugraph.vector_store import ChunkIndex, CollectionNotFoundError, EmbeddingMismatchError

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect:UserWarning")


class TopicModel(FakeModel):
    """Known cosine rankings, with different query and passage prefixes."""

    def encode(self, sentences, **kwargs):
        self.calls.append((sentences, kwargs))
        return [[1.0, 0.0, 0.0, 0.0] if "alpha" in s else [0.0, 1.0, 0.0, 0.0] for s in sentences]


@pytest.fixture
def setup(tmp_path):
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'documents.sqlite3').as_posix()}")
    create_schema(engine)
    documents = DocumentStore(engine)
    client = QdrantClient(":memory:")
    model = TopicModel()
    embedder = Embedder(model, "test-model", "passage: ")
    index = ChunkIndex(client, "chunks")
    index.ensure_collection(embedder.config)
    retriever = DenseRetriever(documents, index, embedder, "query: ")

    def add(name, text, status=ImportStatus.COMPLETED):
        path = tmp_path / f"{name}.pdf"
        path.write_bytes(name.encode())
        record = documents.register(path)
        if status != ImportStatus.PENDING:
            documents.set_status(record.id, ImportStatus.PROCESSING)
        if status == ImportStatus.COMPLETED:
            documents.set_status(record.id, status)
        elif status == ImportStatus.FAILED:
            documents.set_status(record.id, status, "test failure")
        document = DoclingDocument(name=name)
        document.add_heading(text="Topics", prov=prov(3))
        document.add_text(label=DocItemLabel.TEXT, text=text, prov=prov(3))
        chunks = chunk_document(record.id, document, word_tokenizer(), 40)
        index.index_chunks(
            record.id, chunks, embedder.embed_passages([c.embedding_text for c in chunks])
        )
        return record, chunks

    yield documents, client, model, embedder, index, retriever, add
    client.close()
    engine.dispose()


def test_query_uses_its_own_prefix_and_normalization(setup):
    _, _, model, embedder, _, _, _ = setup

    assert embedder.embed_query("alpha question", "query: ") == [1.0, 0.0, 0.0, 0.0]
    assert model.calls == [
        (["query: alpha question"], {"normalize_embeddings": True, "convert_to_numpy": True})
    ]
    embedder.embed_query("alpha question", "")
    assert model.calls[-1][0] == ["alpha question"]
    with pytest.raises(ValueError, match="blank"):
        embedder.embed_query("  ", "query: ")


def test_retrieval_ranks_hits_preserves_sources_and_logs(setup, caplog):
    _, _, model, _, _, retriever, add = setup
    alpha, [chunk] = add("alpha", "alpha source passage")
    add("beta", "beta source passage")
    model.calls.clear()

    with caplog.at_level(logging.INFO, logger="docugraph.retrieval.dense"):
        result = retriever.retrieve(RetrievalRequest(question="  alpha question  ", limit=1))

    assert result.question == "alpha question"
    assert len(result.hits) == 1
    assert result.hits[0].chunk == chunk
    assert result.hits[0].score == pytest.approx(1.0)
    assert result.hits[0].chunk.document_id == alpha.id
    assert result.hits[0].chunk.pages == [3]
    assert result.elapsed_seconds >= 0
    assert model.calls[0][0] == ["query: alpha question"]
    assert "alpha question" in caplog.text and chunk.id in caplog.text


def test_selection_excludes_better_hits_and_reports_unsearchable_documents(setup):
    _, _, _, _, _, retriever, add = setup
    add("alpha", "alpha closest passage")
    beta, _ = add("beta", "beta selected passage")
    failed, _ = add("failed", "alpha leftover passage", ImportStatus.FAILED)
    result = retriever.retrieve(
        RetrievalRequest(question="alpha", document_ids=[beta.id, failed.id, "unknown"])
    )

    assert [h.chunk.document_id for h in result.hits] == [beta.id]
    assert result.scope.not_searchable == sorted([failed.id, "unknown"])


def test_release_status_is_resolved_again_for_each_request(setup):
    documents, _, _, _, _, retriever, add = setup
    record, _ = add("alpha", "alpha passage", ImportStatus.PROCESSING)
    request = RetrievalRequest(question="alpha")

    assert retriever.retrieve(request).hits == []
    documents.set_status(record.id, ImportStatus.COMPLETED)
    assert [h.chunk.document_id for h in retriever.retrieve(request).hits] == [record.id]


@pytest.mark.parametrize("selection", [[], ["unknown"]])
def test_empty_scope_skips_model_and_qdrant(setup, monkeypatch, selection):
    _, _, model, _, index, retriever, add = setup
    add("alpha", "alpha passage")
    model.calls.clear()

    def unexpected(*args):
        pytest.fail("an empty scope must not access Qdrant")

    monkeypatch.setattr(index, "check_collection", unexpected)
    monkeypatch.setattr(index, "search", unexpected)
    assert retriever.retrieve(RetrievalRequest(question="alpha", document_ids=selection)).hits == []
    assert model.calls == []


def test_incompatible_model_is_rejected_before_encoding(setup):
    documents, _, model, _, index, _, add = setup
    add("alpha", "alpha passage")
    other = Embedder(model, "other-model", "passage: ")
    model.calls.clear()

    with pytest.raises(EmbeddingMismatchError):
        DenseRetriever(documents, index, other, "query: ").retrieve(
            RetrievalRequest(question="alpha")
        )
    assert model.calls == []


def test_missing_collection_is_reported_without_creating_it(setup):
    _, client, model, _, index, retriever, add = setup
    add("alpha", "alpha passage")
    client.delete_collection(index.collection)
    model.calls.clear()

    with pytest.raises(CollectionNotFoundError):
        retriever.retrieve(RetrievalRequest(question="alpha"))
    assert not client.collection_exists(index.collection)
    assert model.calls == []


def test_service_errors_propagate_instead_of_returning_empty_hits(setup, monkeypatch):
    _, _, model, _, index, retriever, add = setup
    add("alpha", "alpha passage")

    def fail(*args, **kwargs):
        raise ConnectionError("service unavailable")

    request = RetrievalRequest(question="alpha")
    with monkeypatch.context() as patch:
        patch.setattr(model, "encode", fail)
        with pytest.raises(ConnectionError):
            retriever.retrieve(request)
    monkeypatch.setattr(index, "search", fail)
    with pytest.raises(ConnectionError):
        retriever.retrieve(request)


def test_hybrid_retrieval_adds_keyword_matches_from_released_documents_only(setup, caplog):
    documents, _, model, embedder, index, retriever, add = setup
    alpha, [alpha_chunk] = add("alpha", "alpha passage")
    beta, [beta_chunk] = add("beta", "beta passage about the HDMI port")
    add("failed", "HDMI port HDMI port", ImportStatus.FAILED)
    add("gamma", "gamma passage")
    hybrid = HybridRetriever(documents, index, embedder, "query: ", candidates=5)
    request = RetrievalRequest(question="alpha HDMI", limit=2)
    model.calls.clear()

    with caplog.at_level(logging.INFO, logger="docugraph.retrieval.dense"):
        result = hybrid.retrieve(request)

    # Dense search ranks the "beta" and "gamma" chunks equally; only keywords pick "beta".
    assert [hit.chunk.id for hit in result.hits] == [alpha_chunk.id, beta_chunk.id]
    assert model.calls[0][0] == ["query: alpha HDMI"]
    assert "Hybrid retrieval" in caplog.text and beta_chunk.id in caplog.text


@pytest.mark.parametrize("reverse_ids", [False, True])
@pytest.mark.parametrize("reverse_imports", [False, True])
def test_hybrid_ties_survive_fresh_document_ids_and_import_order(
    setup, monkeypatch, reverse_ids, reverse_imports
):
    documents, _, _, embedder, index, _, add = setup
    names = ["alpha", "beta"]
    ids = [uuid.UUID(int=1), uuid.UUID(int=2)]
    assigned = dict(zip(names, reversed(ids) if reverse_ids else ids, strict=True))
    records = {}
    for name in reversed(names) if reverse_imports else names:
        with monkeypatch.context() as patch:
            patch.setattr(
                "docugraph.ingestion.documents.uuid.uuid4", lambda value=assigned[name]: value
            )
            text = "alpha HDMI HDMI" if name == "alpha" else "beta HDMI"
            records[name], _ = add(name, text)
    # Dense ranks beta first; keywords rank alpha first. Their fused scores are equal.
    hybrid = HybridRetriever(documents, index, embedder, "query: ")
    ordered = sorted(records.values(), key=lambda document: document.sha256)
    assert ordered[0].id == records["alpha"].id
    for selection in (None, [records[name].id for name in reversed(names)]):
        request = RetrievalRequest(question="HDMI", document_ids=selection, limit=2)
        result = hybrid.retrieve(request)
        assert result.hits[0].score == result.hits[1].score
        assert [hit.chunk.document_id for hit in result.hits] == [doc.id for doc in ordered]
        top = hybrid.retrieve(request.model_copy(update={"limit": 1}))
        assert top.hits[0].chunk.document_id == records["alpha"].id


@pytest.mark.parametrize("selection", [[], ["unknown"]])
def test_hybrid_retrieval_with_empty_scope_skips_model_and_qdrant(setup, monkeypatch, selection):
    documents, _, model, embedder, index, _, add = setup
    add("alpha", "alpha passage")
    model.calls.clear()

    def unexpected(*args):
        pytest.fail("an empty scope must not access Qdrant")

    monkeypatch.setattr(index, "check_collection", unexpected)
    monkeypatch.setattr(index, "hybrid_search", unexpected)
    hybrid = HybridRetriever(documents, index, embedder, "query: ")
    request = RetrievalRequest(question="alpha", document_ids=selection)
    assert hybrid.retrieve(request).hits == []
    assert model.calls == []


@pytest.mark.parametrize(
    ("mode", "retriever_type"), [("dense", DenseRetriever), ("hybrid", HybridRetriever)]
)
def test_retrieval_mode_setting_selects_the_retriever(setup, caplog, mode, retriever_type):
    documents, _, model, embedder, index, _, add = setup
    _, [chunk] = add("alpha", "alpha passage")
    settings = Settings(
        _env_file=None, retrieval_mode=mode, embedding_query_prefix="q: ", rerank=False
    )
    retriever = build_retriever(settings, documents, index, embedder)
    model.calls.clear()

    with caplog.at_level(logging.INFO, logger="docugraph.retrieval.dense"):
        result = retriever.retrieve(RetrievalRequest(question="alpha"))

    assert type(retriever) is retriever_type
    assert [hit.chunk.id for hit in result.hits] == [chunk.id]
    assert model.calls[0][0] == ["q: alpha"]
    assert f"{retriever_type.name} retrieval" in caplog.text


@pytest.mark.parametrize(
    "fields",
    [
        {"question": " "},
        {"question": "a", "limit": 0},
        {"question": "a", "limit": 101},
        {"question": "a", "limit": True},
    ],
)
def test_invalid_requests_are_rejected(fields):
    with pytest.raises(ValidationError):
        RetrievalRequest(**fields)


def test_query_prefix_setting_preserves_trailing_space(tmp_path, monkeypatch):
    monkeypatch.delenv("DOCUGRAPH_EMBEDDING_QUERY_PREFIX", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('DOCUGRAPH_EMBEDDING_QUERY_PREFIX="query: "\n', encoding="utf-8")
    assert Settings(_env_file=env_file).embedding_query_prefix == "query: "


@pytest.mark.integration
def test_real_model_retrieves_selected_document_with_source_metadata(tmp_path):
    settings = Settings()
    if not settings.embedding_model_path.is_dir():
        pytest.skip("embedding model not downloaded")
    client = QdrantClient(url=settings.qdrant_url, timeout=5)
    try:
        client.get_collections()
    except Exception as error:
        client.close()
        pytest.skip(f"Qdrant unavailable: {error}")
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'documents.sqlite3').as_posix()}")
    create_schema(engine)
    documents = DocumentStore(engine)
    index = ChunkIndex(client, f"test-retrieval-{uuid.uuid4()}")
    try:
        embedder = Embedder.load(settings.embedding_model_path, settings.embedding_passage_prefix)
        index.ensure_collection(embedder.config)
        records = []
        for name, text in [
            ("english", "The fictional device uses a blue power cable."),
            ("german", "Das erfundene Gerät verwendet ein blaues Stromkabel."),
        ]:
            path = tmp_path / f"{name}.pdf"
            path.write_bytes(name.encode())
            record = documents.register(path)
            documents.set_status(record.id, ImportStatus.PROCESSING)
            document = DoclingDocument(name=name)
            document.add_text(label=DocItemLabel.TEXT, text=text, prov=prov(7))
            chunks = chunk_document(record.id, document, word_tokenizer(), 40)
            index.index_chunks(
                record.id, chunks, embedder.embed_passages([c.embedding_text for c in chunks])
            )
            documents.set_status(record.id, ImportStatus.COMPLETED)
            records.append(record)
        result = DenseRetriever(
            documents, index, embedder, settings.embedding_query_prefix
        ).retrieve(
            RetrievalRequest(
                question="Welche Farbe hat das Stromkabel?", document_ids=[records[1].id]
            )
        )
        assert len(result.hits) == 1
        assert result.hits[0].chunk.document_id == records[1].id
        assert result.hits[0].chunk.pages == [7]
        assert result.hits[0].chunk.sources[0].page_no == 7
        assert "blaues Stromkabel" in result.hits[0].chunk.text
    finally:
        if client.collection_exists(index.collection):
            client.delete_collection(index.collection)
        client.close()
        engine.dispose()
