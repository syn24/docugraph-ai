import hashlib
import logging

import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument
from helpers import (
    FakeCrossEncoder,
    FakeModel,
    evaluation_setup,
    hit,
    prov,
    run_eval,
    word_tokenizer,
)
from qdrant_client import QdrantClient

from docugraph.config import Settings
from docugraph.database import create_db_engine, create_schema
from docugraph.embeddings import Embedder
from docugraph.ingestion.chunking import chunk_document
from docugraph.ingestion.documents import DocumentStore, ImportStatus
from docugraph.retrieval.dense import DenseRetriever, RetrievalRequest, RetrievalResult
from docugraph.retrieval.hybrid import HybridRetriever
from docugraph.retrieval.rerank import Reranker, RerankingRetriever
from docugraph.retrieval.scope import SearchScope
from docugraph.services import build_retriever
from docugraph.startup_check import model_folder_checks
from docugraph.vector_store import ChunkIndex, ScoredChunk

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect:UserWarning")


@pytest.fixture
def documents(tmp_path):
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'documents.sqlite3').as_posix()}")
    create_schema(engine)
    yield DocumentStore(engine)
    engine.dispose()


def register(documents, tmp_path, filename):
    path = tmp_path / filename
    path.write_bytes(filename.encode())
    return documents.register(path)


def doc_hit(record, name, text, score=0.5) -> ScoredChunk:
    chunk = hit(name, text, 10).chunk.model_copy(update={"document_id": record.id})
    return ScoredChunk(chunk=chunk, score=score)


class StubRetriever:
    """Returns fixed hits in search order and records the requests."""

    name = "Stub"

    def __init__(self, hits, not_searchable=()) -> None:
        self.hits = hits
        self.not_searchable = list(not_searchable)
        self.requests: list[RetrievalRequest] = []

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        self.requests.append(request)
        documents = sorted({hit.chunk.document_id for hit in self.hits})
        return RetrievalResult(
            question=request.question,
            scope=SearchScope(document_ids=documents, not_searchable=self.not_searchable),
            hits=self.hits[: request.limit],
            elapsed_seconds=0.0,
        )


def reranking(base, documents, model=None, candidates=10):
    reranker = Reranker(model or FakeCrossEncoder(), "fake-reranker", 512)
    return RerankingRetriever(base, reranker, documents, candidates)


def test_reranker_scores_question_passage_pairs_without_progress_bar():
    model = FakeCrossEncoder(lambda question, passage: 2.0 if "blue" in passage else -1.0)
    reranker = Reranker(model, "fake-reranker", 512)

    assert reranker.score("Which cable?", ["blue cable", "red lamp"]) == [2.0, -1.0]
    assert reranker.score("Which cable?", []) == []
    [(pairs, kwargs)] = model.calls
    assert pairs == [("Which cable?", "blue cable"), ("Which cable?", "red lamp")]
    assert kwargs == {"show_progress_bar": False}


def test_best_hits_are_reordered_by_reranker_score(documents, tmp_path, caplog):
    record = register(documents, tmp_path, "guide.pdf")
    hits = [
        doc_hit(record, "a", "short", 0.9),
        doc_hit(record, "b", "a much longer passage", 0.8),
        doc_hit(record, "c", "medium passage", 0.7),
        doc_hit(record, "d", "the longest passage of them all", 0.6),
    ]
    base = StubRetriever(hits)
    retriever = reranking(base, documents, candidates=3)

    with caplog.at_level(logging.INFO, logger="docugraph.retrieval.rerank"):
        result = retriever.retrieve(RetrievalRequest(question="Which cable?", limit=2))

    assert base.requests[0].limit == 3  # the candidates, more than the final hits
    assert [h.chunk.id for h in result.hits] == ["id-b", "id-c"]  # "d" was no candidate
    assert result.hits[0].score == len("guide\na much longer passage")
    assert retriever.name == "Stub + reranking"
    assert "Reranking:" in caplog.text and "candidates=3" in caplog.text


def test_at_least_the_requested_hits_are_reranked(documents, tmp_path):
    record = register(documents, tmp_path, "guide.pdf")
    hits = [doc_hit(record, name, "x" * length) for name, length in [("a", 1), ("b", 3), ("c", 2)]]
    model = FakeCrossEncoder()
    base = StubRetriever(hits)

    result = reranking(base, documents, model, candidates=2).retrieve(
        RetrievalRequest(question="q", limit=3)
    )

    assert base.requests[0].limit == 3
    assert len(model.calls[0][0]) == 3
    assert [h.chunk.id for h in result.hits] == ["id-b", "id-c", "id-a"]


def test_reranker_sees_each_chunk_with_its_document_file_name(documents, tmp_path):
    samsung = register(documents, tmp_path, "samsung-manual.pdf")
    dell = register(documents, tmp_path, "dell guide.v2.pdf")
    model = FakeCrossEncoder()
    hits = [doc_hit(samsung, "a", "Connect the cable."), doc_hit(dell, "b", "Press the button.")]

    reranking(StubRetriever(hits), documents, model).retrieve(RetrievalRequest(question="q"))

    assert model.calls[0][0] == [
        ("q", "samsung-manual\nConnect the cable."),
        ("q", "dell guide.v2\nPress the button."),
    ]


def test_equal_scores_keep_the_search_order(documents, tmp_path):
    record = register(documents, tmp_path, "guide.pdf")
    hits = [doc_hit(record, name, f"text {name}") for name in "cab"]
    model = FakeCrossEncoder(lambda question, passage: 1.0)

    result = reranking(StubRetriever(hits), documents, model).retrieve(
        RetrievalRequest(question="q")
    )

    assert [h.chunk.id for h in result.hits] == ["id-c", "id-a", "id-b"]


def test_no_hits_need_no_reranker_call_and_keep_the_scope(documents):
    model = FakeCrossEncoder()
    base = StubRetriever([], not_searchable=["missing"])

    result = reranking(base, documents, model).retrieve(RetrievalRequest(question="q"))

    assert result.hits == [] and model.calls == []
    assert result.scope.not_searchable == ["missing"]


@pytest.fixture
def indexed(tmp_path, documents):
    """Two completed documents in an in-memory Qdrant collection with dense and keyword vectors."""
    client = QdrantClient(":memory:")
    embedder = Embedder(FakeModel(), "test-model", "passage: ")
    index = ChunkIndex(client, "chunks")
    index.ensure_collection(embedder.config)
    records = {}
    for name, text in [("selected", "alpha cable"), ("other", "alpha cable preferred")]:
        record = register(documents, tmp_path, f"{name}.pdf")
        documents.set_status(record.id, ImportStatus.PROCESSING)
        document = DoclingDocument(name=name)
        document.add_text(label=DocItemLabel.TEXT, text=text, prov=prov(3))
        chunks = chunk_document(record.id, document, word_tokenizer(), 40)
        index.index_chunks(
            record.id, chunks, embedder.embed_passages([c.embedding_text for c in chunks])
        )
        documents.set_status(record.id, ImportStatus.COMPLETED)
        records[name] = record
    yield index, embedder, records
    client.close()


def test_reranking_never_adds_a_document_outside_the_filter(documents, indexed):
    index, embedder, records = indexed
    model = FakeCrossEncoder(lambda question, passage: 10.0 if "preferred" in passage else 0.0)
    hybrid = HybridRetriever(documents, index, embedder, "query: ")
    request = RetrievalRequest(question="alpha cable", document_ids=[records["selected"].id])

    result = reranking(hybrid, documents, model).retrieve(request)

    assert result.hits
    assert {h.chunk.document_id for h in result.hits} == {records["selected"].id}
    assert all("preferred" not in passage for _, passage in model.calls[0][0])


def test_settings_build_the_reranking_retriever_with_its_candidate_counts(
    documents, indexed, monkeypatch
):
    index, embedder, _ = indexed
    settings = Settings(_env_file=None, rerank=True, rerank_candidates=7, hybrid_candidates=9)
    searches = []
    original = index.hybrid_search

    def recording(vector, question, scope, limit, candidates):
        searches.append((limit, candidates))
        return original(vector, question, scope, limit, candidates)

    monkeypatch.setattr(index, "hybrid_search", recording)
    model = FakeCrossEncoder()
    retriever = build_retriever(
        settings, documents, index, embedder, Reranker(model, "fake-reranker", 512)
    )

    retriever.retrieve(RetrievalRequest(question="alpha", limit=2))

    assert type(retriever) is RerankingRetriever and retriever.name == "Hybrid + reranking"
    assert searches == [(7, 9)]
    assert len(model.calls) == 1


def test_reranking_setting_needs_a_reranker_and_is_on_by_default(documents, indexed):
    index, embedder, _ = indexed
    reranker = Reranker(FakeCrossEncoder(), "fake-reranker", 512)

    with pytest.raises(ValueError, match="no reranker"):
        build_retriever(Settings(_env_file=None), documents, index, embedder)
    default = build_retriever(Settings(_env_file=None), documents, index, embedder, reranker)
    plain = build_retriever(
        Settings(_env_file=None, rerank=False), documents, index, embedder, reranker
    )
    dense = build_retriever(
        Settings(_env_file=None, retrieval_mode="dense", rerank=True),
        documents,
        index,
        embedder,
        reranker,
    )

    assert type(default) is RerankingRetriever and default.name == "Hybrid + reranking"
    assert type(plain) is HybridRetriever
    assert type(dense) is RerankingRetriever and dense.name == "Dense + reranking"
    assert type(dense._retriever) is DenseRetriever


def test_startup_check_requires_the_reranker_folder_only_when_reranking(tmp_path):
    settings = Settings(
        _env_file=None,
        docling_models_path=tmp_path,
        embedding_model_path=tmp_path,
        reranker_model_path=tmp_path / "missing",
        rerank=False,
    )

    assert "Reranker model" not in [c.name for c in model_folder_checks(settings)]
    [check] = [
        c
        for c in model_folder_checks(settings.model_copy(update={"rerank": True}))
        if c.name == "Reranker model"
    ]
    assert check.status == "error" and "docs/setup.md" in check.hint


def test_evaluation_run_reranks_and_records_the_reranker(tmp_path, caplog):
    model_dir = tmp_path / "rerank-model"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"weights")
    setup = evaluation_setup(
        tmp_path,
        retrieval_mode="hybrid",
        reranker=Reranker(FakeCrossEncoder(), "rerank-model", 256),
        rerank=True,
        rerank_candidates=3,
        rerank_max_tokens=256,
        reranker_model_path=model_dir,
        retrieval_limit=1,
    )
    try:
        with caplog.at_level(logging.INFO, logger="docugraph.retrieval.rerank"):
            record = run_eval(setup)
    finally:
        setup["close"]()

    config = record.config
    assert (config.retrieval, config.retrieval_limit, config.hybrid_candidates) == ("hybrid", 1, 20)
    assert config.rerank_model == "rerank-model"
    assert config.rerank_weights_sha256 == hashlib.sha256(b"weights").hexdigest()
    assert (config.rerank_candidates, config.rerank_max_tokens) == (3, 256)
    assert caplog.text.count("Reranking:") == len(record.cases)
    assert all(len(case.retrieved) <= 1 for case in record.cases)


def test_evaluation_run_without_reranking_records_none(tmp_path):
    setup = evaluation_setup(tmp_path, retrieval_mode="hybrid", hybrid_candidates=6)
    try:
        record = run_eval(setup)
    finally:
        setup["close"]()

    config = record.config
    assert config.hybrid_candidates == 6
    assert config.rerank_model is config.rerank_weights_sha256 is None
    assert config.rerank_candidates is config.rerank_max_tokens is None


@pytest.mark.integration
def test_real_reranker_prefers_the_relevant_passage_in_both_languages():
    settings = Settings()
    if not settings.reranker_model_path.is_dir():
        pytest.skip("reranker model not downloaded")
    reranker = Reranker.load(settings.reranker_model_path, settings.rerank_max_tokens)

    english = reranker.score(
        "Which screws does the VESA mount use?",
        ["fictional-guide\nScrew dimension: M4 x 10 mm.", "fictional-guide\nThe LED is white."],
    )
    german = reranker.score(
        "Wie schwer ist der Monitor ohne Standfuß?",
        ["handbuch\nGewicht ohne Standfuß: 6,7 kg.", "handbuch\nDrücken Sie die Netztaste."],
    )

    assert english[0] > english[1]
    assert german[0] > german[1]
