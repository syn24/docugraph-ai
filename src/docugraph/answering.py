"""Answer a question from the selected documents, or report why there is no answer."""

import logging
from enum import StrEnum
from typing import Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from docugraph.generation.answer import AnswerGenerator, AnswerStatus, GeneratedAnswer
from docugraph.generation.context import ContextSource, build_context
from docugraph.retrieval.dense import RetrievalRequest, RetrievalResult, Retriever

logger = logging.getLogger(__name__)


class KnowledgeGap(StrEnum):
    """Why a question was not answered."""

    NO_SEARCHABLE_DOCUMENTS = "no_searchable_documents"  # nothing completed in the selection
    NO_MATCHING_PASSAGES = "no_matching_passages"  # the search found no passage
    NOT_IN_SOURCES = "not_in_sources"  # the model found no answer in the passages it was given


# Fixed non-answers; the model is not asked to phrase them, so they cannot contain claims.
NON_ANSWERS = {
    KnowledgeGap.NO_SEARCHABLE_DOCUMENTS: (
        "No answer: none of the selected documents has been imported completely."
    ),
    KnowledgeGap.NO_MATCHING_PASSAGES: (
        "No answer: no passage in the selected documents matches the question."
    ),
    KnowledgeGap.NOT_IN_SOURCES: (
        "No answer: the passages found in the selected documents do not contain the answer."
    ),
}


# Gaps found before the model is asked; only these answers have no generation.
_GAPS_BEFORE_GENERATION = {KnowledgeGap.NO_SEARCHABLE_DOCUMENTS, KnowledgeGap.NO_MATCHING_PASSAGES}


class SearchPass(BaseModel):
    """One search with the answer from its passages; the adaptive flow may run two."""

    model_config = ConfigDict(frozen=True)

    query: str
    retrieved_chunk_ids: list[str]
    cited_chunk_ids: list[str]
    status: AnswerStatus
    gap: KnowledgeGap | None
    retrieval_seconds: float
    # None when the model was not asked because there was nothing to answer from.
    generation_seconds: float | None
    # Time to rewrite the question into this query; None for the user's own question.
    rewrite_seconds: float | None = None


class QuestionAnswer(BaseModel):
    """The result for one question: an answer with its status, or a non-answer with a reason.

    The top-level fields describe the final answer; `passes` lists every completed search
    pass in order (the last one gave the final answer unless a failed follow-up fell back to
    the first), and `decisions` gives the adaptive flow's short reasons for its route.
    """

    model_config = ConfigDict(frozen=True)

    question: str
    status: AnswerStatus
    text: str
    gap: KnowledgeGap | None
    citations: list[ContextSource]
    unknown_citations: list[str]
    searched_document_ids: list[str]
    # Requested documents that are unknown or not (yet) completed.
    not_searchable: list[str]
    retrieved_chunk_ids: list[str]
    # Totals include follow-up work even when no further pass completes.
    retrieval_seconds: float
    # Answer and rewrite time; None if the model was never asked.
    model_seconds: float | None
    # None when the model was not asked because there was nothing to answer from.
    generation: GeneratedAnswer | None
    passes: list[SearchPass] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _gap_matches_status(self) -> Self:
        if (self.status is AnswerStatus.INSUFFICIENT_EVIDENCE) != (self.gap is not None):
            raise ValueError("a knowledge gap is given exactly for insufficient_evidence")
        if self.gap is not None and (self.text != NON_ANSWERS[self.gap] or self.citations):
            raise ValueError("a non-answer has its fixed text and no citations")
        if (self.generation is None) != (self.gap in _GAPS_BEFORE_GENERATION):
            raise ValueError("the model is asked exactly when there are passages to answer from")
        return self


class Answerer(Protocol):
    """What the API and the evaluation need: one question in, an answer or a gap out."""

    def answer(self, request: RetrievalRequest) -> QuestionAnswer: ...


class QuestionAnswerer:
    """One search pass, then one answer from its passages."""

    def __init__(
        self, retriever: Retriever, generator: AnswerGenerator, context_max_tokens: int
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self._context_max_tokens = context_max_tokens

    def answer(self, request: RetrievalRequest) -> QuestionAnswer:
        """Retrieve, then ask the model only if there are passages to answer from."""
        return self.answer_from(request.question, self.search(request))

    def search(self, request: RetrievalRequest) -> RetrievalResult:
        """The search alone; the request's question is the search query."""
        return self._retriever.retrieve(request)

    def answer_from(self, question: str, retrieval: RetrievalResult) -> QuestionAnswer:
        """Answer the question from these search results, or report why there is no answer.

        The question may differ from the search query, as in a follow-up search.
        """
        context = build_context(retrieval.hits, self._context_max_tokens)
        generation = None
        if not retrieval.scope.document_ids:
            gap = KnowledgeGap.NO_SEARCHABLE_DOCUMENTS
        elif not context.sources:
            if retrieval.hits:
                logger.warning("No retrieved chunk fits into the context budget")
            gap = KnowledgeGap.NO_MATCHING_PASSAGES
        else:
            generation = self._generator.generate(question, context)
            gap = (
                KnowledgeGap.NOT_IN_SOURCES
                if generation.status is AnswerStatus.INSUFFICIENT_EVIDENCE
                else None
            )
        if gap is None:
            status, text = generation.status, generation.text
            citations, unknown = generation.citations, generation.unknown_citations
        else:
            status, text, citations, unknown = (
                AnswerStatus.INSUFFICIENT_EVIDENCE,
                NON_ANSWERS[gap],
                [],
                [],
            )
        logger.info(
            "Question answered: status=%s gap=%s citations=%s not_searchable=%s",
            status,
            gap,
            [c.chunk.id for c in citations],
            retrieval.scope.not_searchable,
        )
        retrieved = [hit.chunk.id for hit in retrieval.hits]
        search_pass = SearchPass(
            query=retrieval.question,
            retrieved_chunk_ids=retrieved,
            cited_chunk_ids=[c.chunk.id for c in citations],
            status=status,
            gap=gap,
            retrieval_seconds=retrieval.elapsed_seconds,
            generation_seconds=generation.elapsed_seconds if generation else None,
        )
        return QuestionAnswer(
            question=question,
            status=status,
            text=text,
            gap=gap,
            citations=citations,
            unknown_citations=unknown,
            searched_document_ids=retrieval.scope.document_ids,
            not_searchable=retrieval.scope.not_searchable,
            retrieved_chunk_ids=retrieved,
            retrieval_seconds=retrieval.elapsed_seconds,
            model_seconds=generation.elapsed_seconds if generation else None,
            generation=generation,
            passes=[search_pass],
        )
