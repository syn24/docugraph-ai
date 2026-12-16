"""Document management: stable IDs, file hashes and import status, stored in the database."""

import hashlib
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, field_validator
from sqlalchemy import DateTime, Enum, Integer, String, Text, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column, sessionmaker

from docugraph.database import Base


class ImportStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


# Only completed documents may be released for search; failed imports can be retried.
ALLOWED_TRANSITIONS: dict[ImportStatus, set[ImportStatus]] = {
    ImportStatus.PENDING: {ImportStatus.PROCESSING},
    ImportStatus.PROCESSING: {ImportStatus.COMPLETED, ImportStatus.FAILED},
    ImportStatus.FAILED: {ImportStatus.PROCESSING},
    ImportStatus.COMPLETED: set(),
}


class DuplicateDocumentError(Exception):
    """A document with the same content (SHA-256) is already registered."""

    def __init__(self, existing: "DocumentRecord") -> None:
        super().__init__(f"Document already registered as {existing.id} ({existing.filename})")
        self.existing = existing


class DocumentNotFoundError(LookupError):
    """No document with the given ID exists."""


class InvalidStatusTransitionError(ValueError):
    """The requested import status change is not allowed."""


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    sha256: Mapped[str] = mapped_column(String(64), unique=True)
    size_bytes: Mapped[int] = mapped_column(Integer)
    status: Mapped[ImportStatus] = mapped_column(
        Enum(
            ImportStatus,
            native_enum=False,
            length=20,
            values_callable=lambda e: [m.value for m in e],
        )
    )
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class DocumentRecord(BaseModel):
    """Read-only view of a document; callers never handle ORM objects."""

    model_config = ConfigDict(from_attributes=True, frozen=True)

    id: str
    filename: str
    sha256: str
    size_bytes: int
    status: ImportStatus
    error_message: str | None
    created_at: datetime
    updated_at: datetime

    @field_validator("created_at", "updated_at")
    @classmethod
    def _as_utc(cls, value: datetime) -> datetime:
        # Stored in UTC; SQLite drops the offset, so values read back would be naive.
        return value if value.tzinfo else value.replace(tzinfo=UTC)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, read in chunks so large PDFs do not load into memory at once."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


class DocumentStore:
    """The only access point to document metadata."""

    def __init__(self, engine) -> None:
        self._sessions = sessionmaker(engine, expire_on_commit=False)

    def register(self, path: Path) -> DocumentRecord:
        """Register a file as a pending import. Raises DuplicateDocumentError for known content."""
        sha256 = sha256_file(path)
        existing = self.find_by_hash(sha256)
        if existing:
            raise DuplicateDocumentError(existing)
        document = Document(
            id=str(uuid.uuid4()),
            filename=path.name,
            sha256=sha256,
            size_bytes=path.stat().st_size,
            status=ImportStatus.PENDING,
        )
        try:
            with self._sessions.begin() as session:
                session.add(document)
        except IntegrityError:
            # Another registration of the same content won the race.
            raise DuplicateDocumentError(self.find_by_hash(sha256)) from None
        return DocumentRecord.model_validate(document)

    def get(self, document_id: str) -> DocumentRecord:
        with self._sessions() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise DocumentNotFoundError(document_id)
            return DocumentRecord.model_validate(document)

    def find_by_hash(self, sha256: str) -> DocumentRecord | None:
        with self._sessions() as session:
            document = session.scalar(select(Document).where(Document.sha256 == sha256))
            return DocumentRecord.model_validate(document) if document else None

    def list_documents(self, status: ImportStatus | None = None) -> list[DocumentRecord]:
        query = select(Document).order_by(Document.created_at, Document.id)
        if status is not None:
            query = query.where(Document.status == status)
        with self._sessions() as session:
            return [DocumentRecord.model_validate(d) for d in session.scalars(query)]

    def set_status(
        self, document_id: str, status: ImportStatus, error_message: str | None = None
    ) -> DocumentRecord:
        """Change the import status; FAILED requires an error message, other statuses clear it."""
        if (status == ImportStatus.FAILED) != bool(error_message):
            raise ValueError("An error message is required for FAILED and only allowed there")
        with self._sessions.begin() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise DocumentNotFoundError(document_id)
            if status not in ALLOWED_TRANSITIONS[document.status]:
                raise InvalidStatusTransitionError(f"{document.status} -> {status}")
            document.status = status
            document.error_message = error_message
            session.flush()
            return DocumentRecord.model_validate(document)
