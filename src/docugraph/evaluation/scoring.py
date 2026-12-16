"""Answer scoring: refusals and source support automatically, answer quality by assessment.

The rule is documented in `evaluation/README.md` ("Answer Scoring"). Automatic parts use the
passage mapping of `docugraph.evaluation.retrieval`; the answer verdict comes from a stored
assessment of the exact answer text, so an identical answer in a later run is not assessed again.
"""

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from docugraph.answering import QuestionAnswer
from docugraph.evaluation.dataset import EvalCase, Language, Passage, Tag, normalize_text
from docugraph.evaluation.retrieval import chunk_contains
from docugraph.generation.answer import AnswerStatus
from docugraph.generation.context import ContextSource

Verdict = Literal["correct", "partial", "wrong"]
# The author's assessments are manual; an agent's assessments are model-based judgments.
Assessor = Literal["author", "claude-code", "codex"]
MANUAL_ASSESSORS = {"author"}


class Response(StrEnum):
    ANSWERED = "answered"  # answer whose citations all name sources given to the model
    UNVERIFIED = "unverified"  # answer without citations or with an unknown citation
    REFUSED = "refused"  # knowledge gap (insufficient evidence)


class Support(StrEnum):
    """How much of the case's evidence the cited chunks contain."""

    COMPLETE = "complete"  # every evidence group
    PARTIAL = "partial"  # some groups
    NONE = "none"  # no group, or nothing cited


class Outcome(StrEnum):
    CORRECT_REFUSAL = "correct_refusal"  # unanswerable, refused
    ANSWERED_UNANSWERABLE = "answered_unanswerable"  # unanswerable, answered anyway
    FALSE_REFUSAL = "false_refusal"  # answerable, refused
    CORRECT = "correct"  # correct verdict, status answered, complete source support
    CORRECT_UNSUPPORTED = "correct_unsupported"  # correct verdict, citations do not show it
    PARTIAL = "partial"
    WRONG = "wrong"
    PENDING = "pending"  # answer not assessed yet
    EXTRACTION_GAP = "extraction_gap"  # evidence missing from the index; scored separately


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AnswerAssessment(_Model):
    """A verdict on one exact answer text of one case."""

    case_id: str
    # None permits reading old run snapshots; unversioned verdicts are never reused.
    dataset_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    answer: str
    verdict: Verdict
    assessor: Assessor
    note: str = ""


class Assessments:
    """Verdicts for one dataset version, looked up by case and normalized answer text."""

    def __init__(
        self, assessments: Iterable[AnswerAssessment] = (), *, dataset_sha256: str
    ) -> None:
        self._by_key: dict[tuple[str, str], AnswerAssessment] = {}
        seen = set()
        for assessment in assessments:
            key = (assessment.case_id, normalize_text(assessment.answer))
            versioned_key = (assessment.dataset_sha256, *key)
            if versioned_key in seen:
                raise ValueError(f"{key[0]}: answer assessed twice: {assessment.answer!r}")
            seen.add(versioned_key)
            if assessment.dataset_sha256 == dataset_sha256:
                self._by_key[key] = assessment

    def find(self, case_id: str, answer: str) -> AnswerAssessment | None:
        return self._by_key.get((case_id, normalize_text(answer)))


def load_assessments(path: Path, dataset_sha256: str) -> Assessments:
    """Read only verdicts for this dataset hash; missing files or versions mean pending."""
    if not path.exists():
        return Assessments(dataset_sha256=dataset_sha256)
    items = json.loads(path.read_text(encoding="utf-8"))
    return Assessments(
        (AnswerAssessment.model_validate(item) for item in items), dataset_sha256=dataset_sha256
    )


class CaseScore(_Model):
    case_id: str
    language: Language
    tags: list[Tag]
    answerable: bool
    response: Response
    answer: str
    support: Support | None = Field(description="Answerable cases that were answered only.")
    evidence_in_context: bool | None = Field(
        description="Every evidence group was among the sources given to the model "
        "(None for unanswerable cases); separates retrieval from generation errors."
    )
    cited_distractor: bool
    assessment: AnswerAssessment | None
    extraction_gap: bool
    outcome: Outcome


def _contained_groups(
    case: EvalCase, sources: Sequence[ContextSource], document_ids: Mapping[str, str]
) -> int:
    return sum(
        any(chunk_contains(s.chunk, p, document_ids) for s in sources for p in group.any_of)
        for group in case.evidence
    )


def _contains_any(
    sources: Sequence[ContextSource], passages: Sequence[Passage], document_ids: Mapping[str, str]
) -> bool:
    return any(chunk_contains(s.chunk, p, document_ids) for s in sources for p in passages)


def score_answer(
    case: EvalCase,
    result: QuestionAnswer,
    document_ids: Mapping[str, str],
    assessments: Assessments,
    extraction_gap: bool = False,
) -> CaseScore:
    """Score one answer; extraction_gap marks a case whose evidence is not in the index."""
    response = {
        AnswerStatus.ANSWERED: Response.ANSWERED,
        AnswerStatus.UNVERIFIED: Response.UNVERIFIED,
        AnswerStatus.INSUFFICIENT_EVIDENCE: Response.REFUSED,
    }[result.status]
    given = result.generation.sources if result.generation else []
    support = evidence_in_context = None
    if case.answerable:
        evidence_in_context = _contained_groups(case, given, document_ids) == len(case.evidence)
        if response is not Response.REFUSED:
            found = _contained_groups(case, result.citations, document_ids)
            support = (
                Support.COMPLETE
                if found == len(case.evidence)
                else Support.PARTIAL
                if found
                else Support.NONE
            )
    assessment = None
    if case.answerable and response is not Response.REFUSED:
        assessment = assessments.find(case.id, result.text)
    return CaseScore(
        case_id=case.id,
        language=case.language,
        tags=case.tags,
        answerable=case.answerable,
        response=response,
        answer=result.text,
        support=support,
        evidence_in_context=evidence_in_context,
        cited_distractor=_contains_any(result.citations, case.distractors, document_ids),
        assessment=assessment,
        extraction_gap=extraction_gap,
        outcome=_outcome(case.answerable, response, support, assessment, extraction_gap),
    )


def reassess(score: CaseScore, assessments: Assessments) -> CaseScore:
    """The same score with the current assessments, e.g. for a stored run assessed later."""
    if not score.answerable or score.response is Response.REFUSED:
        return score
    assessment = assessments.find(score.case_id, score.answer)
    outcome = _outcome(True, score.response, score.support, assessment, score.extraction_gap)
    return score.model_copy(update={"assessment": assessment, "outcome": outcome})


def _outcome(
    answerable: bool,
    response: Response,
    support: Support | None,
    assessment: AnswerAssessment | None,
    extraction_gap: bool,
) -> Outcome:
    if not answerable:
        if response is Response.REFUSED:
            return Outcome.CORRECT_REFUSAL
        return Outcome.ANSWERED_UNANSWERABLE
    if extraction_gap:
        return Outcome.EXTRACTION_GAP
    if response is Response.REFUSED:
        return Outcome.FALSE_REFUSAL
    if assessment is None:
        return Outcome.PENDING
    if assessment.verdict != "correct":
        return Outcome(assessment.verdict)
    if response is Response.ANSWERED and support is Support.COMPLETE:
        return Outcome.CORRECT
    return Outcome.CORRECT_UNSUPPORTED


class ScoreSummary(_Model):
    cases: int
    outcomes: dict[Outcome, int] = Field(description="Every outcome, including zero counts.")
    unanswerable: int
    answerable: int = Field(description="Answerable cases without an extraction gap.")
    correct_refusal_rate: float | None = Field(description="Refused / unanswerable cases.")
    false_refusal_rate: float | None = Field(description="Refused / answerable cases.")
    complete_support_rate: float | None = Field(
        description="Complete source support / answerable cases that were answered."
    )
    correct_rate: float | None = Field(description="Outcome correct / answerable cases.")
    manual_assessments: int
    model_based_assessments: int


def summarize_scores(scores: Iterable[CaseScore]) -> ScoreSummary:
    scores = list(scores)
    outcomes = Counter(score.outcome for score in scores)
    unanswerable = [s for s in scores if not s.answerable]
    answerable = [s for s in scores if s.answerable and not s.extraction_gap]
    answered = [s for s in answerable if s.response is not Response.REFUSED]
    assessors = [s.assessment.assessor for s in answerable if s.assessment]

    def rate(part: int, whole: int) -> float | None:
        return part / whole if whole else None

    return ScoreSummary(
        cases=len(scores),
        outcomes={outcome: outcomes[outcome] for outcome in Outcome},
        unanswerable=len(unanswerable),
        answerable=len(answerable),
        correct_refusal_rate=rate(outcomes[Outcome.CORRECT_REFUSAL], len(unanswerable)),
        false_refusal_rate=rate(outcomes[Outcome.FALSE_REFUSAL], len(answerable)),
        complete_support_rate=rate(
            sum(s.support is Support.COMPLETE for s in answered), len(answered)
        ),
        correct_rate=rate(outcomes[Outcome.CORRECT], len(answerable)),
        manual_assessments=sum(a in MANUAL_ASSESSORS for a in assessors),
        model_based_assessments=sum(a not in MANUAL_ASSESSORS for a in assessors),
    )
