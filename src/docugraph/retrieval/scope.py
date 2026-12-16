"""Which documents a search may use: only completed imports, optionally narrowed by the user."""

from collections.abc import Collection

from pydantic import BaseModel, ConfigDict

from docugraph.ingestion.documents import DocumentStore, ImportStatus


class SearchScope(BaseModel):
    model_config = ConfigDict(frozen=True)

    # Tie-break order: search_scope uses document SHA-256, stable across fresh imports.
    # Callers constructing a scope directly must supply their intended document order.
    document_ids: list[str]
    # Requested documents that are unknown or not (yet) completed, for a clear message.
    not_searchable: list[str] = []


def search_scope(documents: DocumentStore, requested: Collection[str] | None = None) -> SearchScope:
    """Resolve the documents a search may use.

    The SQLite import status is the only release criterion: points of pending, processing or
    failed imports may exist in Qdrant (e.g. after a failed cleanup) but are never searched.
    """
    completed = [
        d.id
        for d in sorted(documents.list_documents(ImportStatus.COMPLETED), key=lambda d: d.sha256)
    ]
    if requested is None:
        return SearchScope(document_ids=completed)
    released = set(completed)
    return SearchScope(
        document_ids=[d for d in completed if d in set(requested)],
        not_searchable=sorted(set(requested) - released),
    )
