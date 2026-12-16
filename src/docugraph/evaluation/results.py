"""Stored evaluation runs: listing, re-scoring with the current assessments, CSV export.

A run record keeps the assessments that existed when it ran. Verdicts added later (for example
after the author reviewed Claude Code's proposals) apply when a run is read here, so answers need
not be generated again; retrieval metrics do not depend on assessments and stay as recorded.
"""

import csv
import io
import logging
import re
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from docugraph.evaluation.dataset import Split
from docugraph.evaluation.retrieval import DEFAULT_CUTOFFS, RetrievalSummary
from docugraph.evaluation.run import RUN_FILE, CaseRun, PipelineConfig, RunRecord
from docugraph.evaluation.scoring import ScoreSummary, load_assessments, reassess, summarize_scores

logger = logging.getLogger(__name__)

_RUN_ID = re.compile(r"^\d{8}T\d{6}Z-[a-z-]+$")


class RunNotFoundError(LookupError):
    """No readable run record with this ID."""


class RunOverview(BaseModel):
    """One row of the run list: what was run, with which configuration, and the summaries."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    started_at: datetime
    split: Split
    cases: int
    case_filter: list[str] | None
    git_commit: str | None
    git_dirty: bool | None
    config: PipelineConfig
    retrieval_summary: RetrievalSummary
    score_summary: ScoreSummary
    errors: list[str]
    seconds: float


def rescore(record: RunRecord) -> RunRecord:
    """The run with verdicts from its assessments file as it is now."""
    assessments = load_assessments(Path(record.assessments_file), record.eval_set_sha256)
    cases = [
        case.model_copy(update={"score": reassess(case.score, assessments)}) if case.score else case
        for case in record.cases
    ]
    return record.model_copy(
        update={
            "cases": cases,
            "score_summary": summarize_scores(case.score for case in cases if case.score),
        }
    )


class RunStore:
    """Run records under the runs folder, one subfolder per run."""

    def __init__(self, runs_dir: Path) -> None:
        self._runs_dir = runs_dir

    def list_runs(self) -> list[RunOverview]:
        """Readable runs, newest first; records in an outdated format are skipped and logged."""
        overviews = []
        if not self._runs_dir.is_dir():
            return overviews
        for path in sorted(self._runs_dir.glob(f"*/{RUN_FILE}"), reverse=True):
            try:
                record = rescore(_load(path))
            except (ValidationError, ValueError) as error:
                logger.warning("Skipping unreadable run record %s: %s", path, error)
                continue
            overviews.append(
                RunOverview(
                    run_id=record.run_id,
                    started_at=record.started_at,
                    split=record.split,
                    cases=len(record.cases),
                    case_filter=record.case_filter,
                    git_commit=record.git_commit,
                    git_dirty=record.git_dirty,
                    config=record.config,
                    retrieval_summary=record.retrieval_summary,
                    score_summary=record.score_summary,
                    errors=record.errors,
                    seconds=record.seconds,
                )
            )
        return overviews

    def get_run(self, run_id: str) -> RunRecord:
        # The ID becomes a path: accept only the generated form, never "..\" or a drive.
        path = self._runs_dir / run_id / RUN_FILE
        if not _RUN_ID.match(run_id) or not path.is_file():
            raise RunNotFoundError(run_id)
        try:
            return rescore(_load(path))
        except (ValidationError, ValueError) as error:
            raise RunNotFoundError(f"{run_id} (unreadable record: {error})") from error


def _load(path: Path) -> RunRecord:
    return RunRecord.model_validate_json(path.read_text(encoding="utf-8"))


CSV_COLUMNS = [
    "run_id",
    "case_id",
    "language",
    "answerable",
    "tags",
    "searched_documents",
    "status",
    "gap",
    "passes",
    "search_queries",
    "decisions",
    "outcome",
    "verdict",
    "assessor",
    "source_support",
    "evidence_in_context",
    "cited_distractor",
    "extraction_gap",
    "group_ranks",
    *(f"recall@{k}" for k in DEFAULT_CUTOFFS),
    *(f"complete@{k}" for k in DEFAULT_CUTOFFS),
    "reciprocal_rank",
    "distractor_rank",
    "cited_pages",
    "seconds",
    "retrieval_seconds",
    "generation_seconds",
    "load_seconds",
    "prompt_tokens",
    "output_tokens",
    "truncated",
    "error",
    "question",
    "expected_answer",
    "answer",
]


def cases_csv(record: RunRecord) -> str:
    """One row per case; lists are joined with "; " (search queries with " | "), missing
    values are empty."""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for case in record.cases:
        writer.writerow(_row(record.run_id, case))
    return out.getvalue()


def _row(run_id: str, case: CaseRun) -> dict[str, object]:
    score, retrieval = case.score, case.retrieval
    assessment = score.assessment if score else None
    row: dict[str, object] = {
        "run_id": run_id,
        "case_id": case.case_id,
        "language": case.language,
        "answerable": case.answerable,
        "tags": "; ".join(score.tags if score else []),
        "searched_documents": "; ".join(case.documents),
        "status": case.status,
        "gap": case.gap,
        "passes": len(case.passes) or None,
        "search_queries": " | ".join(p.query for p in case.passes) or None,
        "decisions": "; ".join(case.decisions) or None,
        "outcome": score.outcome if score else None,
        "verdict": assessment.verdict if assessment else None,
        "assessor": assessment.assessor if assessment else None,
        "source_support": score.support if score else None,
        "evidence_in_context": score.evidence_in_context if score else None,
        "cited_distractor": score.cited_distractor if score else None,
        "extraction_gap": score.extraction_gap if score else None,
        "group_ranks": "; ".join("-" if r is None else str(r) for r in retrieval.group_ranks)
        if retrieval
        else None,
        "reciprocal_rank": retrieval.reciprocal_rank if retrieval else None,
        "distractor_rank": retrieval.distractor_rank if retrieval else None,
        "cited_pages": "; ".join(
            f"{chunk.document} p. {', '.join(map(str, chunk.pages))}"
            for chunk in case.retrieved
            if chunk.cited
        ),
        "seconds": round(case.seconds, 3),
        "retrieval_seconds": case.retrieval_seconds,
        "generation_seconds": case.generation_seconds,
        "load_seconds": case.load_seconds,
        "prompt_tokens": case.prompt_tokens,
        "output_tokens": case.output_tokens,
        "truncated": case.truncated,
        "error": case.error,
        "question": case.question,
        "expected_answer": case.expected_answer,
        "answer": case.answer,
    }
    for k in DEFAULT_CUTOFFS:
        row[f"recall@{k}"] = retrieval.recall_at(k) if retrieval else None
        row[f"complete@{k}"] = retrieval.complete_at(k) if retrieval else None
    return {key: "" if value is None else value for key, value in row.items()}
