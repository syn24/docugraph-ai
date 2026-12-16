"""Reranking: a cross-encoder reorders the best search hits by question/passage relevance."""

import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from docugraph.ingestion.chunking import Chunk
from docugraph.ingestion.documents import DocumentStore
from docugraph.retrieval.dense import RetrievalRequest, RetrievalResult, Retriever
from docugraph.vector_store import ScoredChunk

logger = logging.getLogger(__name__)


class CrossEncoderModel(Protocol):
    """The part of Sentence-Transformers' CrossEncoder that Reranker uses."""

    def predict(self, sentences: list[tuple[str, str]], **kwargs) -> Sequence[float]: ...


class Reranker:
    def __init__(self, model: CrossEncoderModel, model_name: str, max_tokens: int) -> None:
        self._model = model
        self.model_name = model_name
        self.max_tokens = max_tokens

    @classmethod
    def load(cls, model_path: Path, max_tokens: int) -> "Reranker":
        """Load the model from its local folder on the CPU; no download."""
        from sentence_transformers import CrossEncoder

        if not model_path.is_dir():
            raise FileNotFoundError(f"Reranker model folder not found: {model_path}")
        model = CrossEncoder(
            str(model_path), device="cpu", max_length=max_tokens, local_files_only=True
        )
        return cls(model, model_name=model_path.name, max_tokens=max_tokens)

    def score(self, question: str, passages: list[str]) -> list[float]:
        """One relevance score per passage; higher is more relevant, not a probability."""
        if not passages:
            return []
        scores = self._model.predict(
            [(question, passage) for passage in passages], show_progress_bar=False
        )
        return [float(score) for score in scores]


def rerank_text(document_name: str, chunk: Chunk) -> str:
    """The reranker input for a chunk. Chunk text names no manual; without the document name
    the reranker ranked, for example, Dell power steps above the Samsung passage for a Samsung
    question (Step 10 trial)."""
    return f"{document_name}\n{chunk.embedding_text}"


class RerankingRetriever:
    """Search with the wrapped retriever, then reorder its best hits with the reranker.

    The wrapped retriever applies release check and document filter; reranking only reorders
    its hits and never adds a chunk. At least `candidates` hits, and at least the requested
    number, are reranked; ties keep the search order.
    """

    def __init__(
        self,
        retriever: Retriever,
        reranker: Reranker,
        documents: DocumentStore,
        candidates: int,
    ) -> None:
        self._retriever = retriever
        self._reranker = reranker
        self._documents = documents
        self._candidates = candidates
        self.name = f"{retriever.name} + reranking"

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        start = time.perf_counter()
        searched = self._retriever.retrieve(
            request.model_copy(update={"limit": max(request.limit, self._candidates)})
        )
        names = {
            document_id: Path(self._documents.get(document_id).filename).stem
            for document_id in {hit.chunk.document_id for hit in searched.hits}
        }
        scores = self._reranker.score(
            request.question,
            [rerank_text(names[hit.chunk.document_id], hit.chunk) for hit in searched.hits],
        )
        ranked = sorted(zip(scores, searched.hits, strict=True), key=lambda pair: -pair[0])
        hits = [ScoredChunk(chunk=hit.chunk, score=score) for score, hit in ranked]
        hits = hits[: request.limit]
        elapsed = time.perf_counter() - start
        logger.info(
            "Reranking: question=%r candidates=%d chunks=%s elapsed=%.3fs",
            request.question,
            len(searched.hits),
            [hit.chunk.id for hit in hits],
            elapsed,
        )
        return searched.model_copy(update={"hits": hits, "elapsed_seconds": elapsed})
