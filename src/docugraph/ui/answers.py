"""How answers, knowledge gaps and sources are shown, independent of Streamlit."""

from collections.abc import Mapping, Sequence
from typing import Any

from docugraph.ui.documents import Notice, document_labels, escape_markdown

# What the user can do about each knowledge gap; added to the API's fixed non-answer text.
GAP_HINTS = {
    "no_searchable_documents": "Select at least one ready document in the sidebar.",
    "no_matching_passages": "Rephrase the question or select other documents.",
    "not_in_sources": "The documents may not cover this question; rephrasing it may help.",
}
PAGE_NOTE = (
    "PDF pages count the pages of the file from 1; they can differ from the page numbers "
    "printed in the document."
)


def pdf_pages_label(pages: Sequence[int]) -> str:
    """Label page positions in the file, e.g. "PDF page 34", "PDF pages 34–35"."""
    ordered = sorted(set(pages))
    if not ordered:
        return "PDF page unknown"
    if len(ordered) == 1:
        return f"PDF page {ordered[0]}"
    if ordered == list(range(ordered[0], ordered[-1] + 1)):
        return f"PDF pages {ordered[0]}–{ordered[-1]}"
    return "PDF pages " + ", ".join(str(page) for page in ordered)


def markdown_text(text: str) -> str:
    """Show model and document text literally, keeping its line breaks."""
    return escape_markdown(text).replace("\n", "  \n")


def source_documents(
    citations: Sequence[dict[str, Any]], known: Mapping[str, str]
) -> dict[str, str]:
    """Document names of the cited documents, the same as in the document list.

    A document missing from that list (e.g. it could not be loaded) gets its file name, told
    apart from equal names among the cited documents by the start of its ID.
    """
    cited = {c["document_id"]: c["filename"] for c in citations}
    fallback = document_labels([{"id": id_, "filename": name} for id_, name in cited.items()])
    return {id_: known.get(id_, fallback[id_]) for id_ in cited}


def source_title(citation: dict[str, Any], document: str) -> str:
    """Markdown title of a source: label, document, PDF page position and nearest heading."""
    parts = [f"[{citation['label']}]", document, pdf_pages_label(citation["pdf_pages"])]
    if citation["headings"]:
        parts.append(citation["headings"][-1])
    return escape_markdown(" · ".join(parts))


def status_notice(answer: dict[str, Any]) -> Notice:
    """What the status means for the user; a citation is not proof that the answer is right."""
    status = answer["status"]
    if status == "insufficient_evidence":
        return Notice("info", f"{answer['text']} {GAP_HINTS.get(answer['gap'], '')}".strip())
    if status == "unverified":
        unknown = answer["unknown_citations"]
        reason = (
            f"it cites sources that were not retrieved ({', '.join(unknown)})"
            if unknown
            else "it cites no source"
        )
        return Notice(
            "warning", f"Not verified: {reason}. Check it against the passages before using it."
        )
    return Notice(
        "success",
        "Answered from the cited passages. Check them: a citation shows where the answer "
        "comes from, not that it is correct.",
    )


def run_details(answer: dict[str, Any]) -> str:
    parts = [f"Search {answer['retrieval_seconds']:.1f} s"]
    if answer["generation_seconds"] is not None:
        parts.append(f"answer {answer['generation_seconds']:.1f} s with {answer['model']}")
    return " · ".join(parts)
