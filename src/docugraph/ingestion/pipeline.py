"""Import pipeline: register, store, extract, chunk, embed and index one PDF.

The SQLite status is the source of truth: a document is COMPLETED only after all of its chunks
are indexed. Any failure marks it FAILED with the error and removes vectors already written.
"""

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from docling_core.types.doc import DoclingDocument
from pydantic import BaseModel, ConfigDict
from transformers import PreTrainedTokenizerBase

from docugraph.embeddings import Embedder
from docugraph.ingestion.chunking import chunk_document
from docugraph.ingestion.documents import (
    DocumentRecord,
    DocumentStore,
    DuplicateDocumentError,
    ImportStatus,
)
from docugraph.ingestion.storage import FileStore
from docugraph.vector_store import ChunkIndex

logger = logging.getLogger(__name__)

MAX_ERROR_LENGTH = 1000
INTERRUPTED_MESSAGE = "Import interrupted before completion"


class EmptyDocumentError(ValueError):
    """The extraction contains no text to index (e.g. a scanned PDF without a text layer)."""


class ImportResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    document: DocumentRecord
    # True if the content was already registered; the existing document is returned as is.
    duplicate: bool = False
    chunk_count: int = 0


class Importer:
    def __init__(
        self,
        documents: DocumentStore,
        files: FileStore,
        index: ChunkIndex,
        extract: Callable[[Path], DoclingDocument],
        embedder: Embedder,
        tokenizer: PreTrainedTokenizerBase,
        chunk_max_tokens: int,
    ) -> None:
        self._documents = documents
        self._files = files
        self._index = index
        self._extract = extract
        self._embedder = embedder
        self._tokenizer = tokenizer
        self._chunk_max_tokens = chunk_max_tokens

    def import_file(self, path: Path) -> ImportResult:
        """Import a PDF. Known content is not imported twice; a failed import is retried."""
        registered = self.register(path)
        return registered if registered.duplicate else self.run(registered.document, path)

    def register(self, path: Path) -> ImportResult:
        """Register a PDF without importing it, so a caller can run the import later.

        Returns duplicate=True for known content that needs no import; a failed import is
        returned as not duplicate, to be run again.
        """
        try:
            return ImportResult(document=self._documents.register(path))
        except DuplicateDocumentError as duplicate:
            existing = duplicate.existing
            if existing.status != ImportStatus.FAILED:
                # COMPLETED, or PENDING/PROCESSING in a running import: nothing to do.
                logger.info("Duplicate of %s (%s), not imported", existing.id, existing.status)
                return ImportResult(document=existing, duplicate=True)
            logger.info("Retrying failed import of %s", existing.id)
            return ImportResult(document=existing)

    def recover_interrupted(self) -> list[DocumentRecord]:
        """Mark imports left PENDING or PROCESSING by a crash as FAILED and remove their vectors.

        Call only at startup, while no import is running (single-process application).
        """
        recovered = []
        for status in (ImportStatus.PENDING, ImportStatus.PROCESSING):
            for record in self._documents.list_documents(status):
                if status == ImportStatus.PENDING:
                    self._documents.set_status(record.id, ImportStatus.PROCESSING)
                self._remove_vectors(record.id)
                recovered.append(
                    self._documents.set_status(record.id, ImportStatus.FAILED, INTERRUPTED_MESSAGE)
                )
                logger.warning("Import of %s was interrupted; marked as failed", record.id)
        return recovered

    def run(self, record: DocumentRecord, source: Path) -> ImportResult:
        """Import a registered PDF; every failure ends in FAILED with its error message."""
        self._documents.set_status(record.id, ImportStatus.PROCESSING)
        timings: dict[str, float] = {}
        try:
            with _timed(timings, "store"):
                self._files.save_original(record, source)
            with _timed(timings, "extract"):
                extraction = self._load_or_extract(record.id)
            with _timed(timings, "chunk"):
                chunks = chunk_document(
                    record.id,
                    extraction,
                    self._tokenizer,
                    self._chunk_max_tokens,
                    self._embedder.config.passage_prefix,
                )
            if not chunks:
                raise EmptyDocumentError("No text found to index; scanned PDFs are not supported")
            with _timed(timings, "embed"):
                vectors = self._embedder.embed_passages([c.embedding_text for c in chunks])
            with _timed(timings, "index"):
                self._index.ensure_collection(self._embedder.config)
                self._index.index_chunks(record.id, chunks, vectors)
        except Exception as error:
            logger.exception("Import of %s (%s) failed", record.id, record.filename)
            self._remove_vectors(record.id)
            message = f"{type(error).__name__}: {error}"[:MAX_ERROR_LENGTH]
            failed = self._documents.set_status(record.id, ImportStatus.FAILED, message)
            return ImportResult(document=failed)
        completed = self._documents.set_status(record.id, ImportStatus.COMPLETED)
        logger.info(
            "Imported %s (%s): %d chunks, %s",
            record.id,
            record.filename,
            len(chunks),
            ", ".join(f"{step} {seconds:.1f}s" for step, seconds in timings.items()),
        )
        return ImportResult(document=completed, chunk_count=len(chunks))

    def _load_or_extract(self, document_id: str) -> DoclingDocument:
        # A retry after a later failure (e.g. Qdrant unreachable) skips the slow extraction.
        if self._files.has_extraction(document_id):
            return self._files.load_extraction(document_id)
        extraction = self._extract(self._files.original_path(document_id))
        self._files.save_extraction(document_id, extraction)
        return extraction

    def _remove_vectors(self, document_id: str) -> None:
        """Best effort: if Qdrant is unreachable, leftover points stay hidden by the status."""
        try:
            self._index.delete_document(document_id)
        except Exception:
            logger.exception("Could not remove vectors of %s", document_id)


@contextmanager
def _timed(timings: dict[str, float], step: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[step] = time.perf_counter() - start
