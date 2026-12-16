import math
import uuid
from pathlib import Path

import httpx
import pytest
from helpers import FakeModel
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from docugraph.config import Settings
from docugraph.embeddings import Embedder, EmbeddingConfig
from docugraph.errors import ServiceResponseError, ServiceTimeoutError, ServiceUnavailableError
from docugraph.ingestion.chunking import Chunk, ChunkSource
from docugraph.keywords import KeywordConfig, passage_weights
from docugraph.retrieval.scope import SearchScope
from docugraph.vector_store import DENSE, KEYWORDS, RRF_K, ChunkIndex, EmbeddingMismatchError

CONFIG = EmbeddingConfig(model="test-model", dimension=4, passage_prefix="passage: ")
DOC_A = "6f1c2a7e-0d4b-4c39-9a51-3e8f5b2d7c10"
DOC_B = "0b9e4d3c-7a21-4f6e-8c55-1d2e3f4a5b6c"

# The in-memory client ignores payload indexes; the integration test checks the real server.
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect:UserWarning")


def make_chunk(document_id: str, index: int, page: int = 1) -> Chunk:
    source = ChunkSource(
        item_ref=f"#/texts/{index}",
        label="text",
        page_no=page,
        bbox=(50.0, 700.0, 550.0, 680.0),
        coord_origin="BOTTOMLEFT",
    )
    return Chunk(
        id=str(uuid.uuid5(uuid.UUID(document_id), str(index))),
        document_id=document_id,
        index=index,
        headings=["Specifications"],
        text=f"Chunk {index}",
        embedding_text=f"Specifications\nChunk {index}",
        pages=[page],
        sources=[source],
        token_count=10,
    )


def unit_vector(axis: int, dimension: int = 4) -> list[float]:
    return [1.0 if i == axis else 0.0 for i in range(dimension)]


@pytest.fixture
def client():
    client = QdrantClient(":memory:")
    yield client
    client.close()


@pytest.fixture
def index(client):
    index = ChunkIndex(client, "chunks", batch_size=2)
    index.ensure_collection(CONFIG)
    return index


def index_document(index, document_id, count, page=1):
    chunks = [make_chunk(document_id, i, page) for i in range(count)]
    index.index_chunks(document_id, chunks, [unit_vector(i % 4) for i in range(count)])
    return chunks


def test_embedder_adds_the_passage_prefix_and_normalizes():
    model = FakeModel()
    embedder = Embedder(model, model_name="test-model", passage_prefix="passage: ")

    vectors = embedder.embed_passages(["Storage temperature", "Lagertemperatur"])

    [(sentences, kwargs)] = model.calls
    assert sentences == ["passage: Storage temperature", "passage: Lagertemperatur"]
    assert kwargs["normalize_embeddings"] is True
    assert vectors == [[0.5] * 4, [0.5] * 4]
    assert embedder.config == CONFIG
    assert embedder.embed_passages([]) == []


def test_new_collection_has_dense_and_keyword_vectors_and_records_their_config(client, index):
    config = client.get_collection("chunks").config

    assert config.params.vectors[DENSE].size == 4
    assert config.params.vectors[DENSE].distance == models.Distance.COSINE
    assert config.params.sparse_vectors[KEYWORDS].modifier == models.Modifier.IDF
    assert config.metadata == {
        "embedding": CONFIG.model_dump(),
        "keywords": KeywordConfig().model_dump(),
    }


def test_collection_without_keyword_vectors_is_rejected_with_a_re_import_hint(client):
    # The layout before Step 9: one unnamed dense vector, the embedding config as metadata.
    client.create_collection(
        "legacy",
        vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
        metadata=CONFIG.model_dump(),
    )

    with pytest.raises(EmbeddingMismatchError, match="before keyword search") as raised:
        ChunkIndex(client, "legacy").check_collection(CONFIG)
    # All three storage settings must change together, or the files count as imported.
    for setting in ("DATA_DIR", "DATABASE_URL", "QDRANT_COLLECTION"):
        assert f"DOCUGRAPH_{setting}" in str(raised.value)


def test_collection_built_with_another_keyword_config_is_rejected(client, index):
    other = KeywordConfig(tokenizer_version=2)

    with pytest.raises(EmbeddingMismatchError, match="fresh storage"):
        ChunkIndex(client, "chunks", keywords=other).ensure_collection(CONFIG)


def test_existing_collection_with_the_same_config_is_reused(client, index):
    index_document(index, DOC_A, 3)

    ChunkIndex(client, "chunks").ensure_collection(CONFIG)

    assert index.count() == 3


@pytest.mark.parametrize(
    "other",
    [
        CONFIG.model_copy(update={"model": "bge-m3"}),
        CONFIG.model_copy(update={"passage_prefix": ""}),
    ],
)
def test_collection_built_with_another_embedding_config_is_rejected(client, index, other):
    with pytest.raises(EmbeddingMismatchError):
        ChunkIndex(client, "chunks").ensure_collection(other)


def test_points_carry_chunk_id_and_source_metadata(client, index):
    [chunk] = index_document(index, DOC_A, 1, page=34)

    [point] = client.retrieve("chunks", [chunk.id], with_payload=True)

    assert point.id == chunk.id
    assert point.payload["document_id"] == DOC_A
    assert point.payload["pages"] == [34]
    assert point.payload["headings"] == ["Specifications"]
    assert point.payload["sources"][0]["page_no"] == 34
    assert point.payload["sources"][0]["bbox"] == [50.0, 700.0, 550.0, 680.0]
    assert Chunk.model_validate({"id": point.id, **point.payload}) == chunk


def test_reindexing_replaces_old_points_and_keeps_other_documents(index):
    index_document(index, DOC_A, 5)
    index_document(index, DOC_B, 2)

    index_document(index, DOC_A, 3)  # a re-import with fewer chunks

    assert index.count(DOC_A) == 3
    assert index.count(DOC_B) == 2


def test_delete_document_removes_only_its_points(index):
    index_document(index, DOC_A, 3)
    index_document(index, DOC_B, 2)

    index.delete_document(DOC_A)
    index.delete_document(DOC_A)  # repeated delete is not an error

    assert index.count(DOC_A) == 0
    assert index.count(DOC_B) == 2


def test_document_filter_restricts_search(index):
    index_document(index, DOC_A, 2)
    [b_chunk] = index_document(index, DOC_B, 1)

    hits = index.search(unit_vector(0), SearchScope(document_ids=[DOC_B]), 5)

    assert [hit.chunk.id for hit in hits] == [b_chunk.id]


def test_points_carry_bm25_keyword_weights_of_the_embedding_text(client, index):
    [chunk] = index_document(index, DOC_A, 1)

    [point] = client.retrieve("chunks", [chunk.id], with_vectors=True)

    expected = passage_weights(chunk.embedding_text, KeywordConfig())
    assert point.vector[KEYWORDS].indices == expected.indices
    assert point.vector[KEYWORDS].values == pytest.approx(expected.values)


def index_texts(index, document_id, texts, vectors):
    chunks = [
        make_chunk(document_id, i).model_copy(update={"text": text, "embedding_text": text})
        for i, text in enumerate(texts)
    ]
    index.index_chunks(document_id, chunks, vectors)
    return chunks


def test_hybrid_search_finds_keyword_matches_that_dense_search_ranks_low(index):
    # Dense search prefers the chunk along axis 0; only the other one names the port.
    dense_best, keyword_match, unrelated = index_texts(
        index,
        DOC_A,
        ["Connect the cable", "HDMI port version 2.0", "Clean the screen"],
        [unit_vector(0), unit_vector(1), unit_vector(2)],
    )
    scope = SearchScope(document_ids=[DOC_A])

    dense = index.search(unit_vector(0), scope, 1)
    hybrid = index.hybrid_search(unit_vector(0), "Which HDMI port?", scope, 2, candidates=3)

    assert [hit.chunk.id for hit in dense] == [dense_best.id]
    assert {hit.chunk.id for hit in hybrid} == {dense_best.id, keyword_match.id}
    assert unrelated.id not in {hit.chunk.id for hit in hybrid}
    assert all(hit.chunk.text for hit in hybrid)  # payload restored, not only IDs


def test_hybrid_search_applies_the_document_filter_to_both_branches(index):
    # The other document is the best dense *and* keyword match; it must never appear.
    index_texts(index, DOC_B, ["HDMI port HDMI port"], [unit_vector(0)])
    [allowed] = index_texts(index, DOC_A, ["Clean the screen"], [unit_vector(3)])

    hits = index.hybrid_search(
        unit_vector(0), "HDMI port", SearchScope(document_ids=[DOC_A]), 5, candidates=5
    )

    assert [hit.chunk.id for hit in hits] == [allowed.id]
    assert index.hybrid_search(unit_vector(0), "HDMI", SearchScope(document_ids=[]), 5, 5) == []


def test_hybrid_search_orders_equal_rrf_scores_by_document_position(index):
    first, _ = index_texts(
        index, DOC_A, ["HDMI port", "Clean the screen"], [unit_vector(0), unit_vector(1)]
    )
    scope = SearchScope(document_ids=[DOC_A])

    # One candidate per branch: one chunk is dense rank 1, the other keyword rank 1, so both
    # get the same RRF score. The earlier chunk wins whichever branch found it.
    keyword_tie = index.hybrid_search(unit_vector(1), "HDMI", scope, 1, candidates=1)
    dense_tie = index.hybrid_search(unit_vector(0), "screen", scope, 1, candidates=1)

    assert [hit.chunk.id for hit in keyword_tie] == [first.id]
    assert [hit.chunk.id for hit in dense_tie] == [first.id]
    assert keyword_tie[0].score == pytest.approx(1 / RRF_K)  # Qdrant counts ranks from 0


def test_hybrid_search_without_word_tokens_falls_back_to_dense_search(index):
    dense_best, _ = index_texts(
        index, DOC_A, ["Connect the cable", "HDMI port"], [unit_vector(0), unit_vector(1)]
    )
    scope = SearchScope(document_ids=[DOC_A])

    hits = index.hybrid_search(unit_vector(0), "?!", scope, 1, candidates=5)

    assert [hit.chunk.id for hit in hits] == [dense_best.id]
    assert hits[0].score == pytest.approx(1.0)  # a cosine score, not an RRF score


def test_chunks_returns_all_chunks_of_one_document_in_order(client, index):
    stored = index_document(index, DOC_A, 5)  # three scroll pages of batch_size 2
    index_document(index, DOC_B, 2)

    assert index.chunks(DOC_A) == stored
    assert ChunkIndex(client, "missing").chunks(DOC_A) == []


@pytest.mark.parametrize(
    ("error", "expected", "message"),
    [
        (
            ResponseHandlingException(httpx.ConnectError("refused")),
            ServiceUnavailableError,
            "Qdrant is not reachable. Check that it is running",
        ),
        (
            ResponseHandlingException(httpx.ConnectTimeout("refused")),
            ServiceUnavailableError,
            "not reachable",
        ),
        (
            ResponseHandlingException(httpx.ReadTimeout("slow")),
            ServiceTimeoutError,
            "did not answer in time",
        ),
        (
            UnexpectedResponse(500, "Internal Server Error", b"", httpx.Headers()),
            ServiceResponseError,
            "HTTP 500: Internal Server Error",
        ),
    ],
)
def test_qdrant_errors_become_service_errors(client, index, monkeypatch, error, expected, message):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(client, "collection_exists", fail)
    calls = [
        lambda: index.search(unit_vector(0), SearchScope(document_ids=[DOC_A]), 3),
        lambda: index.hybrid_search(
            unit_vector(0), "HDMI", SearchScope(document_ids=[DOC_A]), 3, 5
        ),
        lambda: index.check_collection(CONFIG),
        lambda: index.index_chunks(DOC_A, [make_chunk(DOC_A, 0)], [unit_vector(0)]),
        lambda: index.delete_document(DOC_A),
        lambda: index.count(),
        lambda: index.chunks(DOC_A),
    ]
    for call in calls:
        with pytest.raises(expected, match=message) as raised:
            call()
        assert raised.value.service == "Qdrant"


def test_mismatched_chunks_and_vectors_are_rejected(index):
    chunks = [make_chunk(DOC_A, i) for i in range(2)]

    with pytest.raises(ValueError):
        index.index_chunks(DOC_A, chunks, [unit_vector(0)])
    with pytest.raises(ValueError):
        index.index_chunks(DOC_B, chunks, [unit_vector(0), unit_vector(1)])
    assert index.count() == 0


@pytest.mark.integration
def test_real_model_and_qdrant_round_trip():
    settings = Settings()
    if not settings.embedding_model_path.is_dir():
        pytest.skip("embedding model not downloaded")
    embedder = Embedder.load(settings.embedding_model_path, settings.embedding_passage_prefix)
    client = QdrantClient(url=settings.qdrant_url)
    index = ChunkIndex(client, f"test-{uuid.uuid4()}")
    try:
        index.ensure_collection(embedder.config)
        chunks = [make_chunk(DOC_A, i) for i in range(3)]
        vectors = embedder.embed_passages([c.embedding_text for c in chunks])
        index.index_chunks(DOC_A, chunks, vectors)
        other = index_texts(index, DOC_B, ["Chunk 1 HDMI"], vectors[:1])

        assert embedder.config.dimension == 384
        assert all(math.isclose(math.hypot(*v), 1.0, abs_tol=1e-4) for v in vectors)
        assert index.count(DOC_A) == 3
        assert "document_id" in client.get_collection(index.collection).payload_schema
        # Hybrid search on the server: the other document's matching text and identical vector
        # stay out of both branches.
        question = embedder.embed_query("Chunk 1", settings.embedding_query_prefix)
        hits = index.hybrid_search(question, "Chunk 1", SearchScope(document_ids=[DOC_A]), 3, 3)
        assert 1 in [hit.chunk.index for hit in hits]
        assert {hit.chunk.document_id for hit in hits} == {DOC_A}
        assert other[0].id not in {hit.chunk.id for hit in hits}
    finally:
        client.delete_collection(index.collection)
        client.close()


def test_default_collection_name():
    assert Settings(_env_file=None).qdrant_collection == "chunks"


def test_embedder_load_reports_a_missing_model_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        Embedder.load(Path(tmp_path / "missing"), "passage: ")
