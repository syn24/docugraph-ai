"""Hybrid retrieval: dense and BM25 keyword search over completed imports, fused with RRF."""

from docugraph.embeddings import Embedder
from docugraph.ingestion.documents import DocumentStore
from docugraph.retrieval.dense import DenseRetriever, RetrievalRequest
from docugraph.retrieval.scope import SearchScope
from docugraph.vector_store import ChunkIndex, ScoredChunk

# Chunks each branch contributes to the fusion; the Step 9 trial used 20 (four times the
# default number of hits).
DEFAULT_CANDIDATES = 20


class HybridRetriever(DenseRetriever):
    """Same release check, model check and logging as dense retrieval; only the search differs."""

    name = "Hybrid"

    def __init__(
        self,
        documents: DocumentStore,
        index: ChunkIndex,
        embedder: Embedder,
        query_prefix: str,
        candidates: int = DEFAULT_CANDIDATES,
    ) -> None:
        super().__init__(documents, index, embedder, query_prefix)
        self._candidates = candidates

    def _search(
        self, vector: list[float], request: RetrievalRequest, scope: SearchScope
    ) -> list[ScoredChunk]:
        return self._index.hybrid_search(
            vector, request.question, scope, request.limit, self._candidates
        )
