"""Store uploaded PDFs and import them one at a time in a background thread."""

import logging
import re
import shutil
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path, PureWindowsPath
from typing import BinaryIO

from docugraph.ingestion.pipeline import Importer, ImportResult

logger = logging.getLogger(__name__)

PDF_SIGNATURE = b"%PDF-"
_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


class InvalidUploadError(ValueError):
    """The upload is not a PDF, is empty or exceeds the size limit."""


class ImportQueue:
    """One worker thread: Docling and the embedding model need their memory only once.

    The document is registered before the response, so the caller gets its ID and can poll
    the import status. As the only importer of the process, the queue marks imports left
    unfinished by an earlier run as FAILED when it is created; imports still queued at
    shutdown are recovered that way at the next start.
    """

    def __init__(self, importer: Importer, uploads_dir: Path, max_upload_bytes: int) -> None:
        self._importer = importer
        self._uploads_dir = uploads_dir
        self._max_upload_bytes = max_upload_bytes
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="import")
        self._lock = threading.Lock()
        self._queued: set[str] = set()
        importer.recover_interrupted()
        # No worker is active yet. Only UUID folders created by this queue are temporary.
        if uploads_dir.exists():
            root = uploads_dir.resolve()
            for folder in uploads_dir.iterdir():
                if (
                    re.fullmatch(r"[0-9a-f]{32}", folder.name)
                    and folder.is_dir()
                    and not folder.is_symlink()
                    and not folder.is_junction()
                    and folder.resolve().parent == root
                ):
                    shutil.rmtree(folder, ignore_errors=True)

    def submit(self, upload: BinaryIO, filename: str | None) -> ImportResult:
        """Store and register the upload, then queue its import unless nothing is to be done."""
        path = self._store_upload(upload, filename)
        try:
            registered = self._importer.register(path)
            with self._lock:
                # A failed import uploaded again while its retry is queued is not run twice.
                if registered.duplicate or registered.document.id in self._queued:
                    _remove_upload(path)
                    return registered.model_copy(update={"duplicate": True})
                self._queued.add(registered.document.id)
        except BaseException:
            _remove_upload(path)
            raise
        try:
            future = self._executor.submit(self._run, registered, path)
        except BaseException:
            self._finish(registered.document.id, path)
            raise
        # Done callbacks also run for cancelled jobs, whose worker never gets to run.
        future.add_done_callback(partial(self._finished, registered.document.id, path))
        logger.info("Queued import of %s (%s)", registered.document.id, path.name)
        return registered

    def shutdown(self) -> None:
        """Finish the running import, drop queued ones (they are recovered at the next start)."""
        self._executor.shutdown(wait=True, cancel_futures=True)

    def _run(self, registered: ImportResult, path: Path) -> None:
        try:
            self._importer.run(registered.document, path)
        except Exception:
            # run() records import failures itself; this catches errors around it.
            logger.exception("Import of %s could not be run", registered.document.id)

    def _finished(self, document_id: str, path: Path, _future: Future) -> None:
        self._finish(document_id, path)

    def _finish(self, document_id: str, path: Path) -> None:
        with self._lock:
            self._queued.discard(document_id)
        _remove_upload(path)

    def _store_upload(self, upload: BinaryIO, filename: str | None) -> Path:
        """Copy the upload into its own folder, keeping a safe form of the original name."""
        if upload.read(len(PDF_SIGNATURE)) != PDF_SIGNATURE:
            raise InvalidUploadError("The file is not a PDF")
        upload.seek(0)
        path = self._uploads_dir / uuid.uuid4().hex / safe_filename(filename)
        path.parent.mkdir(parents=True)
        try:
            size = 0
            with path.open("wb") as target:
                while block := upload.read(1 << 20):
                    size += len(block)
                    if size > self._max_upload_bytes:
                        limit = self._max_upload_bytes // (1 << 20)
                        raise InvalidUploadError(f"The file exceeds the limit of {limit} MB")
                    target.write(block)
        except BaseException:
            _remove_upload(path)
            raise
        return path


def safe_filename(filename: str | None) -> str:
    """The base name without path parts or characters Windows does not allow, ending in .pdf.

    PureWindowsPath splits at both "\\" and "/" on every platform; Path on Linux keeps
    "..\\..\\name.pdf" in one piece.
    """
    name = _UNSAFE_FILENAME_CHARS.sub("_", PureWindowsPath(filename or "").name).strip(" .")
    stem = Path(name).stem if name.lower().endswith(".pdf") else name
    return f"{(stem or 'document')[:200]}.pdf"


def _remove_upload(path: Path) -> None:
    shutil.rmtree(path.parent, ignore_errors=True)
