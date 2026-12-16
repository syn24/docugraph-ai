"""File storage for original PDFs and Docling extraction artifacts, outside version control.

Layout: <root>/<document_id>/original.pdf and <root>/<document_id>/extraction.json.
Keeping the extraction lets chunking or the embedding model change without re-running Docling.
"""

import os
import shutil
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from docling_core.types.doc import DoclingDocument

from docugraph.ingestion.documents import DocumentRecord, sha256_file

ORIGINAL_NAME = "original.pdf"
EXTRACTION_NAME = "extraction.json"


class StoredFileMismatchError(ValueError):
    """The stored original does not match the document's registered SHA-256."""


class FileStore:
    """The only access point to stored originals and extraction artifacts."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def document_dir(self, document_id: str) -> Path:
        # Document IDs are UUIDs; rejecting anything else rules out path traversal.
        return self.root / str(uuid.UUID(document_id))

    def original_path(self, document_id: str) -> Path:
        return self.document_dir(document_id) / ORIGINAL_NAME

    def extraction_path(self, document_id: str) -> Path:
        return self.document_dir(document_id) / EXTRACTION_NAME

    def save_original(self, document: DocumentRecord, source: Path) -> Path:
        """Copy the uploaded file and verify it against the registered hash."""
        target = self.original_path(document.id)
        with _atomic_write(target) as temp:
            shutil.copyfile(source, temp)
            if sha256_file(temp) != document.sha256:
                raise StoredFileMismatchError(
                    f"{source.name} does not match the registered hash of {document.id}"
                )
        return target

    def save_extraction(self, document_id: str, extraction: DoclingDocument) -> Path:
        target = self.extraction_path(document_id)
        with _atomic_write(target) as temp:
            temp.write_text(extraction.model_dump_json(), encoding="utf-8")
        return target

    def load_extraction(self, document_id: str) -> DoclingDocument:
        """Raises FileNotFoundError if the document has no stored extraction."""
        text = self.extraction_path(document_id).read_text(encoding="utf-8")
        return DoclingDocument.model_validate_json(text)

    def has_extraction(self, document_id: str) -> bool:
        return self.extraction_path(document_id).is_file()

    def delete(self, document_id: str) -> None:
        """Remove all stored files of a document; missing files are not an error."""
        shutil.rmtree(self.document_dir(document_id), ignore_errors=True)


@contextmanager
def _atomic_write(target: Path) -> Iterator[Path]:
    """Yield a temporary file in the target folder; replace the target with it on success.

    A crash or error mid-write leaves the previous file (or none), never a truncated one.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    os.close(handle)
    temp = Path(name)
    try:
        yield temp
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
