"""Retrieval metrics: where the reference passages of a case appear among the retrieved chunks.

Mapping rule: a chunk *contains* a reference passage when it belongs to the passage's document,
covers the passage's PDF page, and either
- its headings plus text contain the passage's quote, compared after `normalize_text` with
  everything but letters and digits removed (quotes come from the pdfium text layer, chunks
  from Docling, which differ in spacing and dashes), or
- the chunk holds a table and one line (table row) contains the quote's words in order, at most
  three other words apart: the row serializer inserts the column header between a row header
  and its value.
Chunk IDs are never stored in the evaluation set, so the mapping survives re-chunking and
re-indexing.

A case's evidence is a list of groups; a group is *found* at the rank of the first retrieved
chunk that contains any of its passages. Per answerable case at cutoff k:

- recall@k: share of the case's evidence groups found within the first k chunks;
- complete@k: 1 if every group is found within the first k chunks, else 0;
- reciprocal rank: 1 / rank of the first chunk that contains any evidence, 0 if none.

Summaries are unweighted means over cases. Unanswerable cases have no evidence and are not part
of retrieval metrics (their refusals are scored on the answer). A group that no chunk of the
whole index contains cannot be retrieved by any search; such cases are counted as extraction
gaps and kept out of the means, so an extraction loss is not reported as a retrieval failure.
"""

import re
from collections.abc import Iterable, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from docugraph.evaluation.dataset import EvalCase, Language, Passage, Tag, normalize_text
from docugraph.ingestion.chunking import Chunk

DEFAULT_CUTOFFS = (1, 3, 5)
_WORD = re.compile(r"\w+")
_NOT_WORD = re.compile(r"\W+|_")
# The row serializer writes "row header, column header = value"; the column header and "="
# separate words that are adjacent in the PDF.
_MAX_TABLE_GAP = 3


def chunk_contains(chunk: Chunk, passage: Passage, document_ids: Mapping[str, str]) -> bool:
    """Whether the chunk contains the passage; document_ids maps evaluation to indexed IDs."""
    if chunk.document_id != document_ids.get(passage.document) or passage.page not in chunk.pages:
        return False
    if _compact(passage.quote) in _compact("\n".join([*chunk.headings, chunk.text])):
        return True
    if any(source.label == "table" for source in chunk.sources):
        words = _WORD.findall(normalize_text(passage.quote))
        return any(
            _in_order(words, _WORD.findall(normalize_text(line)))
            for line in chunk.text.splitlines()
        )
    return False


def _compact(text: str) -> str:
    """Letters and digits only: spacing, dashes and punctuation differ between extractors
    (pdfium "65 W" vs. Docling "65W", en dash vs. hyphen)."""
    return _NOT_WORD.sub("", normalize_text(text))


def _in_order(words: Sequence[str], line: Sequence[str]) -> bool:
    """Whether words occur in line in order, at most _MAX_TABLE_GAP other words apart."""
    if not words:
        return False
    for start, word in enumerate(line):
        if word != words[0]:
            continue
        position = start
        for expected in words[1:]:
            window = line[position + 1 : position + 2 + _MAX_TABLE_GAP]
            if expected not in window:
                break
            position += 1 + window.index(expected)
        else:
            return True
    return False


def _first_rank(
    chunks: Sequence[Chunk], passages: Iterable[Passage], document_ids: Mapping[str, str]
) -> int | None:
    passages = list(passages)
    for rank, chunk in enumerate(chunks, start=1):
        if any(chunk_contains(chunk, passage, document_ids) for passage in passages):
            return rank
    return None


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CaseRetrieval(_Model):
    """Where one case's evidence appears in its ranked retrieval result."""

    case_id: str
    language: Language
    tags: list[Tag]
    retrieved: int = Field(description="Number of chunks retrieved (the deepest usable cutoff).")
    group_ranks: list[int | None] = Field(
        description="Per evidence group, the 1-based rank of the first chunk containing it."
    )
    extraction_gaps: list[int] = Field(
        default_factory=list,
        description="Indexes of evidence groups that no chunk of the index contains.",
    )
    distractor_rank: int | None = Field(
        default=None, description="Rank of the first chunk containing a distractor passage."
    )

    @property
    def scorable(self) -> bool:
        return not self.extraction_gaps

    def found_at(self, k: int) -> int:
        return sum(rank is not None and rank <= k for rank in self.group_ranks)

    def recall_at(self, k: int) -> float:
        return self.found_at(k) / len(self.group_ranks)

    def complete_at(self, k: int) -> bool:
        return self.found_at(k) == len(self.group_ranks)

    @property
    def first_rank(self) -> int | None:
        return min((rank for rank in self.group_ranks if rank is not None), default=None)

    @property
    def reciprocal_rank(self) -> float:
        return 0.0 if self.first_rank is None else 1 / self.first_rank


def index_gaps(
    case: EvalCase, indexed: Iterable[Chunk], document_ids: Mapping[str, str]
) -> list[int]:
    """Evidence groups of the case that no indexed chunk contains (extraction or chunking loss)."""
    indexed = list(indexed)
    return [
        position
        for position, group in enumerate(case.evidence)
        if not any(chunk_contains(c, p, document_ids) for c in indexed for p in group.any_of)
    ]


def score_case(
    case: EvalCase,
    retrieved: Sequence[Chunk],
    document_ids: Mapping[str, str],
    extraction_gaps: Sequence[int] = (),
) -> CaseRetrieval:
    """Map a ranked retrieval result to the case's evidence groups and distractors."""
    if not case.answerable:
        raise ValueError(f"{case.id}: unanswerable cases have no retrieval evidence")
    return CaseRetrieval(
        case_id=case.id,
        language=case.language,
        tags=case.tags,
        retrieved=len(retrieved),
        group_ranks=[_first_rank(retrieved, group.any_of, document_ids) for group in case.evidence],
        extraction_gaps=list(extraction_gaps),
        distractor_rank=_first_rank(retrieved, case.distractors, document_ids),
    )


class RetrievalSummary(_Model):
    """Unweighted means over the scorable cases."""

    cases: int = Field(description="Scorable cases the means are taken over.")
    extraction_gaps: list[str] = Field(
        description="Cases left out because evidence is not indexed."
    )
    recall_at: dict[int, float]
    complete_at: dict[int, float]
    mrr: float


def summarize(
    results: Iterable[CaseRetrieval], cutoffs: Sequence[int] = DEFAULT_CUTOFFS
) -> RetrievalSummary:
    results = list(results)
    scorable = [result for result in results if result.scorable]
    count = len(scorable)

    def mean(values: Iterable[float]) -> float:
        return sum(values) / count if count else 0.0

    return RetrievalSummary(
        cases=count,
        extraction_gaps=[result.case_id for result in results if not result.scorable],
        recall_at={k: mean(r.recall_at(k) for r in scorable) for k in cutoffs},
        complete_at={k: mean(float(r.complete_at(k)) for r in scorable) for k in cutoffs},
        mrr=mean(r.reciprocal_rank for r in scorable),
    )
