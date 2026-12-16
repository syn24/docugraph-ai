"""Request and response bodies of the HTTP API."""

from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from docugraph.answering import KnowledgeGap, QuestionAnswer, SearchPass
from docugraph.generation.answer import AnswerStatus
from docugraph.generation.context import ContextSource
from docugraph.ingestion.documents import DocumentRecord

MAX_QUESTION_LENGTH = 1000


class ImportResponse(BaseModel):
    document: DocumentRecord
    # True if the content was already imported or is being imported; nothing new was started.
    duplicate: bool


class QuestionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    # None searches all completed documents; an empty list searches none.
    document_ids: list[str] | None = None


class Citation(BaseModel):
    """A cited passage with what is needed to find it in the original PDF."""

    label: str
    document_id: str
    filename: str
    chunk_id: str
    # Page positions in the PDF file (1-based), not the page numbers printed in the document.
    pdf_pages: list[int]
    headings: list[str]
    text: str


class AnswerResponse(BaseModel):
    question: str
    status: AnswerStatus
    # Set exactly for insufficient_evidence: why there is no answer.
    gap: KnowledgeGap | None
    # The answer, or a fixed non-answer text.
    text: str
    citations: list[Citation]
    # Labels the model cited that match no given source; the status is then unverified.
    unknown_citations: list[str]
    searched_document_ids: list[str]
    not_searchable: list[str]
    model: str | None
    # Search time and answer-model time (answers and rewrites), including failed follow-ups.
    retrieval_seconds: float
    generation_seconds: float | None
    # Every completed search pass: query, retrieved and cited chunks, outcome, times. One pass
    # without adaptive search; with it, a second pass shows the follow-up search.
    passes: list[SearchPass]
    # The adaptive flow's short reasons for its route; empty without adaptive search.
    decisions: list[str]

    @classmethod
    def from_result(
        cls, result: QuestionAnswer, filename_of: Callable[[str], str]
    ) -> "AnswerResponse":
        generation = result.generation
        return cls(
            question=result.question,
            status=result.status,
            gap=result.gap,
            text=result.text,
            citations=[_citation(source, filename_of) for source in result.citations],
            unknown_citations=result.unknown_citations,
            searched_document_ids=result.searched_document_ids,
            not_searchable=result.not_searchable,
            model=generation.model if generation else None,
            retrieval_seconds=result.retrieval_seconds,
            generation_seconds=result.model_seconds,
            passes=result.passes,
            decisions=result.decisions,
        )


def _citation(source: ContextSource, filename_of: Callable[[str], str]) -> Citation:
    chunk = source.chunk
    return Citation(
        label=source.label,
        document_id=chunk.document_id,
        filename=filename_of(chunk.document_id),
        chunk_id=chunk.id,
        pdf_pages=chunk.pages,
        headings=chunk.headings,
        text=chunk.text,
    )
