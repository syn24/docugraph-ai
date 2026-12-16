"""Dense retrieval over completed imports, using the document embedding model."""

import logging
import time
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from docugraph.embeddings import Embedder
from docugraph.ingestion.documents import DocumentStore
from docugraph.retrieval.scope import SearchScope, search_scope
from docugraph.vector_store import ChunkIndex, ScoredChunk

logger = logging.getLogger(__name__)


class RetrievalRequest(BaseModel):
    model_config = ConfigDict(frozen=True, str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1)
    # None searches all completed documents; an empty list searches none.
    document_ids: list[str] | None = None
    limit: int = Field(default=5, ge=1, le=100, strict=True)


class RetrievalResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: str
    scope: SearchScope
    hits: list[ScoredChunk]
    elapsed_seconds: float


class Retriever(Protocol):
    """What answering needs from a search: dense, hybrid or reranked."""

    name: str

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult: ...


class DenseRetriever:
    name = "Dense"

    def __init__(
        self,
        documents: DocumentStore,
        index: ChunkIndex,
        embedder: Embedder,
        query_prefix: str,
    ) -> None:
        self._documents = documents
        self._index = index
        self._embedder = embedder
        self._query_prefix = query_prefix

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        """Resolve release status on every request, check the model, then search.

        Empty scopes need neither a model call nor Qdrant. Service errors propagate to the
        caller; an outage must not be mistaken for a successful search with no evidence.
        """
        start = time.perf_counter()
        scope = search_scope(self._documents, request.document_ids)
        hits = []
        if scope.document_ids:
            self._index.check_collection(self._embedder.config)
            vector = self._embedder.embed_query(request.question, self._query_prefix)
            hits = self._search(vector, request, scope)
        elapsed = time.perf_counter() - start
        logger.info(
            "%s retrieval: question=%r documents=%s chunks=%s elapsed=%.3fs",
            self.name,
            request.question,
            scope.document_ids,
            [hit.chunk.id for hit in hits],
            elapsed,
        )
        return RetrievalResult(
            question=request.question, scope=scope, hits=hits, elapsed_seconds=elapsed
        )

    def _search(
        self, vector: list[float], request: RetrievalRequest, scope: SearchScope
    ) -> list[ScoredChunk]:
        return self._index.search(vector, scope, request.limit)
