"""Versioned evaluation questions: documents, cases and the evidence each answer needs.

The JSON files under `evaluation/` are the machine-readable form of the manually verified
question tables (`evaluation/*.md`). References are PDF page positions plus a short verbatim
quote from the PDF text layer, so they stay valid when chunking or chunk IDs change.
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Language = Literal["en", "de"]
Split = Literal["development", "held-out"]
Tag = Literal[
    "table",  # the answer is a table value
    "steps",  # the answer is a sequence of steps
    "multi_passage",  # the answer needs or combines passages from different places
    "model_specific",  # the document covers several models; the question names one
    "cross_document",  # another corpus document specifies a similar value
    "extraction_loss",  # known extraction failure; score separately from retrieval/generation
]

# Soft hyphen, the non-character pdfium reports for soft hyphens, and the word joiner.
_INVISIBLE = dict.fromkeys(map(ord, "­￾⁠"))
_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Comparable form of text from different extractors: invisible break marks removed,
    whitespace collapsed, case folded."""
    text = unicodedata.normalize("NFKC", text).translate(_INVISIBLE)
    return _WHITESPACE.sub(" ", text).strip().casefold()


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EvalDocument(_Model):
    id: str
    file: str = Field(description="Path relative to the manuals folder (data/manuals).")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    language: Language
    pages: int = Field(gt=0)


class Passage(_Model):
    document: str
    page: int = Field(gt=0, description="One-based PDF page position, not the printed number.")
    quote: str = Field(min_length=3, description="Verbatim text from the page's text layer.")


class Evidence(_Model):
    """One fact the answer needs; any of the passages supports it."""

    any_of: list[Passage] = Field(min_length=1)


class Distractor(Passage):
    """A passage that looks relevant but does not answer the question."""


class EvalCase(_Model):
    id: str
    pair: str = Field(description="Shared by the language versions of the same case.")
    language: Language
    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    answerable: bool
    evidence: list[Evidence] = Field(default_factory=list)
    distractors: list[Distractor] = Field(default_factory=list)
    tags: list[Tag] = Field(default_factory=list)
    verified: bool = Field(description="The author checked question, answer and pages in the PDF.")

    @model_validator(mode="after")
    def _evidence_matches_answerability(self) -> "EvalCase":
        if self.answerable and not self.evidence:
            raise ValueError(f"{self.id}: an answerable case needs evidence")
        if not self.answerable and self.evidence:
            raise ValueError(f"{self.id}: an unanswerable case cannot have evidence")
        return self

    def passages(self) -> list[Passage]:
        return [passage for group in self.evidence for passage in group.any_of]


class EvalSet(_Model):
    split: Split
    documents: list[EvalDocument] = Field(min_length=1)
    cases: list[EvalCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> "EvalSet":
        documents = {document.id: document for document in self.documents}
        if len(documents) != len(self.documents):
            raise ValueError("document IDs must be unique")
        ids = [case.id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("case IDs must be unique")
        for case in self.cases:
            for passage in [*case.passages(), *case.distractors]:
                document = documents.get(passage.document)
                if document is None:
                    raise ValueError(f"{case.id}: unknown document {passage.document!r}")
                if passage.page > document.pages:
                    raise ValueError(
                        f"{case.id}: page {passage.page} is beyond {document.id} "
                        f"({document.pages} pages)"
                    )
        return self

    def document(self, document_id: str) -> EvalDocument:
        return next(document for document in self.documents if document.id == document_id)


def load_eval_set(path: Path) -> EvalSet:
    return EvalSet.model_validate(json.loads(path.read_text(encoding="utf-8")))
