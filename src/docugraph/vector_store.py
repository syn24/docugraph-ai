"""Chunk vectors and their source metadata in a Qdrant collection."""

import functools
import logging
from collections.abc import Callable, Sequence

import httpx
from pydantic import BaseModel, ConfigDict
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from docugraph.embeddings import EmbeddingConfig
from docugraph.errors import ServiceResponseError, ServiceUnavailableError, from_transport_error
from docugraph.ingestion.chunking import Chunk
from docugraph.keywords import KeywordConfig, SparseWeights, passage_weights, query_weights
from docugraph.retrieval.scope import SearchScope

logger = logging.getLogger(__name__)

# Named vectors of a point: the dense embedding and the BM25 keyword weights.
DENSE = "dense"
KEYWORDS = "keywords"
# Reciprocal rank fusion constant: score = sum over branches of 1 / (k + rank), with Qdrant
# counting ranks from 0. Qdrant's default, as measured in the Step 9 trial.
RRF_K = 60

FRESH_IMPORT = (
    "import the documents again into fresh storage: set new DOCUGRAPH_DATA_DIR, "
    "DOCUGRAPH_DATABASE_URL and DOCUGRAPH_QDRANT_COLLECTION values together "
    "(docs/setup.md, Re-importing Documents After the Hybrid Search Update)"
)


class EmbeddingMismatchError(ValueError):
    """The collection was built with a different embedding or keyword configuration."""


class CollectionNotFoundError(LookupError):
    """The configured collection is missing; import documents before searching."""


def _qdrant_errors[**P, R](method: Callable[P, R]) -> Callable[P, R]:
    """Turn Qdrant client errors into ServiceErrors with a message for the user."""

    @functools.wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return method(*args, **kwargs)
        except ResponseHandlingException as error:
            logger.warning("Qdrant request failed: %r", error.source)
            if isinstance(error.source, httpx.TransportError):
                raise from_transport_error(
                    "Qdrant",
                    error.source,
                    "Check that it is running (docker compose up -d) and DOCUGRAPH_QDRANT_URL.",
                    "Try again; check the load of the Qdrant container.",
                ) from error
            raise ServiceUnavailableError("Qdrant", f"Qdrant request failed: {error}") from error
        except UnexpectedResponse as error:
            raise ServiceResponseError(
                "Qdrant", f"Qdrant returned HTTP {error.status_code}: {error.reason_phrase}"
            ) from error

    return wrapper


class ScoredChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    # Dense search: cosine similarity; hybrid search: RRF score; reranked: cross-encoder score.
    # Only the order is meaningful, not a confidence.
    score: float


class ChunkIndex:
    """The only access point to the vector store. One point per chunk, ID = chunk ID."""

    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        batch_size: int = 64,
        keywords: KeywordConfig | None = None,
    ) -> None:
        self._client = client
        self.collection = collection
        self._batch_size = batch_size
        self.keywords = keywords or KeywordConfig()

    def metadata(self, embedding: EmbeddingConfig) -> dict:
        """What a collection records about how its vectors were made."""
        return {"embedding": embedding.model_dump(), "keywords": self.keywords.model_dump()}

    @_qdrant_errors
    def ensure_collection(self, embedding: EmbeddingConfig) -> None:
        """Create the collection, or check that it was built with the same configuration.

        Vectors from different models or tokenizers are not comparable; mixing them would
        return meaningless results without any error, so a mismatch requires a re-import.
        Every point gets a dense and a keyword vector, so dense-only and hybrid search use the
        same imports.
        """
        if self._client.collection_exists(self.collection):
            self.check_collection(embedding)
            return
        self._client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(
                    size=embedding.dimension, distance=models.Distance.COSINE
                )
            },
            # Qdrant multiplies the stored term-frequency weights with the collection's IDF.
            sparse_vectors_config={
                KEYWORDS: models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
            metadata=self.metadata(embedding),
        )
        # Every search branch filters by document; the index keeps that filter fast.
        self._client.create_payload_index(
            self.collection, "document_id", models.PayloadSchemaType.KEYWORD, wait=True
        )

    @_qdrant_errors
    def check_collection(self, embedding: EmbeddingConfig) -> None:
        """Check compatibility for search without creating or modifying a collection."""
        if not self._client.collection_exists(self.collection):
            raise CollectionNotFoundError(f"Collection {self.collection} not found")
        stored = self._client.get_collection(self.collection).config.metadata or {}
        expected = self.metadata(embedding)
        if "keywords" not in stored:
            raise EmbeddingMismatchError(
                f"Collection {self.collection} was built before keyword search and has no "
                f"keyword vectors; {FRESH_IMPORT}"
            )
        if stored != expected:
            raise EmbeddingMismatchError(
                f"Collection {self.collection} was built with {stored}, not {expected}; "
                f"{FRESH_IMPORT}"
            )

    @_qdrant_errors
    def index_chunks(
        self, document_id: str, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]
    ) -> None:
        """Replace all points of a document with the given chunks and their vectors."""
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        if any(chunk.document_id != document_id for chunk in chunks):
            raise ValueError(f"All chunks must belong to document {document_id}")
        # Remove old points first: a re-import may produce fewer chunks than before.
        self.delete_document(document_id)
        points = [
            models.PointStruct(
                id=chunk.id,
                vector={
                    DENSE: list(vector),
                    KEYWORDS: _sparse(passage_weights(chunk.embedding_text, self.keywords)),
                },
                payload=chunk.model_dump(mode="json", exclude={"id"}),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(points), self._batch_size):
            self._client.upsert(
                self.collection, points[start : start + self._batch_size], wait=True
            )

    @_qdrant_errors
    def delete_document(self, document_id: str) -> None:
        """Remove a document's points; a no-op if the collection does not exist yet."""
        if not self._client.collection_exists(self.collection):
            return
        self._client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=_document_filter(document_id)),
            wait=True,
        )

    @_qdrant_errors
    def search(
        self, query_vector: Sequence[float], scope: SearchScope, limit: int
    ) -> list[ScoredChunk]:
        """Nearest chunks within the released documents of the scope.

        There is no unfiltered search: an empty scope returns nothing, so points of
        unfinished or failed imports can never appear in results.
        """
        if not scope.document_ids or not self._client.collection_exists(self.collection):
            return []
        points = self._client.query_points(
            self.collection,
            query=list(query_vector),
            using=DENSE,
            query_filter=_scope_filter(scope),
            limit=limit,
            with_payload=True,
        ).points
        return [_scored(p) for p in points]

    @_qdrant_errors
    def hybrid_search(
        self,
        query_vector: Sequence[float],
        question: str,
        scope: SearchScope,
        limit: int,
        candidates: int,
    ) -> list[ScoredChunk]:
        """Dense and keyword search fused by reciprocal rank fusion (RRF) in Qdrant.

        Each branch takes its best `candidates` chunks within the scope; the scope filter is set
        on both branches, so neither can contribute chunks of other documents. A question
        without any word token has no keyword branch and falls back to dense search.
        """
        keywords = query_weights(question)
        if not keywords.indices:
            return self.search(query_vector, scope, limit)
        if not scope.document_ids or not self._client.collection_exists(self.collection):
            return []
        scope_filter = _scope_filter(scope)
        candidates = max(candidates, limit)
        points = self._client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(
                    query=list(query_vector), using=DENSE, filter=scope_filter, limit=candidates
                ),
                models.Prefetch(
                    query=_sparse(keywords), using=KEYWORDS, filter=scope_filter, limit=candidates
                ),
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=RRF_K)),
            query_filter=scope_filter,
            # All fused candidates, so that ties are ordered here and not by Qdrant (see below).
            limit=2 * candidates,
            with_payload=True,
        ).points
        hits = [_scored(p) for p in points]
        # Mirrored ranks give exactly equal RRF scores (one chunk at dense rank 1 only, another
        # at keyword rank 1 only). Qdrant orders such ties arbitrarily, which changed trial
        # results between identical setups. Scope order is based on document content hashes,
        # unlike random document IDs, which change on a fresh import. This resolves final RRF
        # ties only; ties within Qdrant's branch rankings can still affect scores/candidates.
        document_order = {
            document_id: position for position, document_id in enumerate(scope.document_ids)
        }
        hits.sort(
            key=lambda hit: (-hit.score, document_order[hit.chunk.document_id], hit.chunk.index)
        )
        return hits[:limit]

    @_qdrant_errors
    def chunks(self, document_id: str) -> list[Chunk]:
        """All stored chunks of a document in chunk order, without vectors."""
        if not self._client.collection_exists(self.collection):
            return []
        chunks, offset = [], None
        while True:
            points, offset = self._client.scroll(
                self.collection,
                scroll_filter=_document_filter(document_id),
                limit=self._batch_size,
                offset=offset,
                with_payload=True,
            )
            chunks += [Chunk.model_validate({"id": str(p.id), **p.payload}) for p in points]
            if offset is None:
                return sorted(chunks, key=lambda chunk: chunk.index)

    @_qdrant_errors
    def count(self, document_id: str | None = None) -> int:
        if not self._client.collection_exists(self.collection):
            return 0
        count_filter = _document_filter(document_id) if document_id else None
        return self._client.count(self.collection, count_filter=count_filter, exact=True).count


def _scored(point: models.ScoredPoint) -> ScoredChunk:
    return ScoredChunk(
        chunk=Chunk.model_validate({"id": str(point.id), **point.payload}), score=point.score
    )


def _sparse(weights: SparseWeights) -> models.SparseVector:
    return models.SparseVector(indices=weights.indices, values=weights.values)


def _scope_filter(scope: SearchScope) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key="document_id", match=models.MatchAny(any=scope.document_ids))
        ]
    )


def _document_filter(document_id: str) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
    )
