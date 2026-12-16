"""Document list, upload messages and document selection, independent of Streamlit."""

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from docugraph.ui.client import ApiClient, ApiError

STATUS_LABELS = {
    "pending": "Waiting",
    "processing": "Importing",
    "completed": "Ready",
    "failed": "Failed",
}
STATUS_ICONS = {
    "pending": ":material/schedule:",
    "processing": ":material/sync:",
    "completed": ":material/check_circle:",
    "failed": ":material/error:",
}
ACTIVE_STATUSES = {"pending", "processing"}
RETRY_HINT = "To retry a failed import, fix the cause and import the same file again."
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~:$])")


@dataclass(frozen=True)
class Notice:
    level: Literal["success", "info", "warning", "error"]
    text: str


def has_active_imports(documents: Iterable[dict[str, Any]]) -> bool:
    return any(document["status"] in ACTIVE_STATUSES for document in documents)


def completed_ids(documents: Iterable[dict[str, Any]]) -> list[str]:
    return [d["id"] for d in documents if d["status"] == "completed"]


def document_labels(documents: Sequence[dict[str, Any]]) -> dict[str, str]:
    """File names as labels; equal names get the start of their ID to tell them apart."""
    counts = Counter(document["filename"] for document in documents)
    return {
        d["id"]: d["filename"] if counts[d["filename"]] == 1 else f"{d['filename']} ({d['id'][:8]})"
        for d in documents
    }


def escape_markdown(text: str) -> str:
    """Show file names and error texts literally, e.g. "a_b_.pdf" not in italics."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


@dataclass(frozen=True)
class DocumentEntry:
    """One line of the document list: Markdown for name and status, plus a plain error."""

    markdown: str
    error: str


def format_duration(seconds: float) -> str:
    """E.g. "45 s" or "2 min 05 s"; a negative value (clock skew) counts as 0."""
    minutes, rest = divmod(max(0, int(seconds)), 60)
    return f"{minutes} min {rest:02d} s" if minutes else f"{rest} s"


def document_entries(documents: Sequence[dict[str, Any]], now: datetime) -> list[DocumentEntry]:
    """One entry per document; a running import shows how long it has been running."""
    labels = document_labels(documents)
    entries = []
    for d in documents:
        markdown = (
            f"{STATUS_ICONS.get(d['status'], '')} {STATUS_LABELS.get(d['status'], d['status'])}"
            f" · {escape_markdown(labels[d['id']])}"
        )
        if d["status"] == "processing":
            # The status change to processing is the last update before the import ends.
            started = datetime.fromisoformat(d["updated_at"])
            markdown += f" · {format_duration((now - started).total_seconds())}"
        entries.append(DocumentEntry(markdown=markdown, error=d.get("error_message") or ""))
    return entries


def next_selection(
    selected: Sequence[str] | None, known: Sequence[str] | None, completed: Sequence[str]
) -> list[str]:
    """Keep the user's choice among completed documents and add newly completed ones.

    On the first call (nothing known yet) all completed documents are selected. A document
    the user deselected stays deselected; one that completed since the last call is added,
    because it was most likely just imported to be asked about.
    """
    if selected is None or known is None:
        return list(completed)
    kept = [document_id for document_id in selected if document_id in completed]
    added = [document_id for document_id in completed if document_id not in known]
    return kept + [document_id for document_id in added if document_id not in kept]


def upload_files(client: ApiClient, files: Iterable[tuple[str, bytes]]) -> list[Notice]:
    """Start one import per file; one failing file does not stop the others."""
    notices = []
    for filename, content in files:
        try:
            result = client.upload(filename, content)
        except ApiError as error:
            notices.append(Notice("error", f"{filename}: {error}"))
            continue
        if result["duplicate"]:
            status = STATUS_LABELS.get(result["document"]["status"], "known").lower()
            notices.append(
                Notice("info", f"{filename}: this content is already in the list ({status}).")
            )
        else:
            notices.append(Notice("success", f"{filename}: import started."))
    return notices
