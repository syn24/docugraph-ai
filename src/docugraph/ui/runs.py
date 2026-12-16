"""Presentation of evaluation runs from the API: table rows, labels and case details."""

from collections.abc import Sequence
from typing import Any

from docugraph.ui.answers import markdown_text

CUTOFFS = ("1", "3", "5")
MANUAL_ASSESSORS = {"author"}
FLAG_LABELS = {"in_context": "given to the model", "cited": "cited"}
SAMPLE_NOTE = (
    "Small sample: the development set has 26 independent questions (44 cases with the German "
    "translations), so differences of one or two cases between runs are not meaningful. "
    "Model-based verdicts (assessor claude-code or codex) are judgments by an AI agent, not "
    "manual assessments."
)


def percent(value: float | None) -> str:
    return "–" if value is None else f"{value:.0%}"


def assessor_kind(assessor: str) -> str:
    return "manual" if assessor in MANUAL_ASSESSORS else "model-based"


def run_rows(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One comparison row per run: configuration that differs between variants, then results."""
    rows = []
    for run in runs:
        config, retrieval, scores = run["config"], run["retrieval_summary"], run["score_summary"]
        commit = (run["git_commit"] or "unknown")[:7] + (" (changed)" if run["git_dirty"] else "")
        rows.append(
            {
                "Run": run["run_id"],
                "Split": run["split"],
                "Cases": f"{run['cases']}" + (" (subset)" if run["case_filter"] else ""),
                "Commit": commit,
                "Retrieval": config["retrieval"],
                "Embedding": config["embedding_model"],
                "Answer model": config["answer_model"],
                **{f"Recall@{k}": percent(retrieval["recall_at"].get(k)) for k in CUTOFFS},
                "MRR": f"{retrieval['mrr']:.2f}",
                "Correct": percent(scores["correct_rate"]),
                "Correct refusals": percent(scores["correct_refusal_rate"]),
                "False refusals": percent(scores["false_refusal_rate"]),
                "Complete sources": percent(scores["complete_support_rate"]),
                "Pending": scores["outcomes"].get("pending", 0),
                "Assessments": f"{scores['manual_assessments']} manual, "
                f"{scores['model_based_assessments']} model-based",
            }
        )
    return rows


def case_rows(cases: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        score, retrieval = case["score"] or {}, case["retrieval"] or {}
        assessment = score.get("assessment")
        ranks = retrieval.get("group_ranks")
        rows.append(
            {
                "Case": case["case_id"],
                "Language": case["language"],
                "Outcome": "error" if case["error"] else score.get("outcome"),
                "Verdict": f"{assessment['verdict']} ({assessor_kind(assessment['assessor'])})"
                if assessment
                else "",
                "Sources": score.get("support") or "",
                "Evidence given to model": _yes_no(score.get("evidence_in_context")),
                "Evidence ranks": ", ".join("–" if r is None else str(r) for r in ranks)
                if ranks
                else "",
                "Seconds": round(case["seconds"], 1),
                "Question": case["question"],
            }
        )
    return rows


def _yes_no(value: bool | None) -> str:
    return "" if value is None else "yes" if value else "no"


def outcomes(cases: Sequence[dict[str, Any]]) -> list[str]:
    """Outcomes present in the run, in order of first appearance."""
    return list(dict.fromkeys(row["Outcome"] for row in case_rows(cases)))


def filter_cases(
    cases: Sequence[dict[str, Any]], outcome_filter: Sequence[str], languages: Sequence[str]
) -> list[dict[str, Any]]:
    """Cases whose outcome and language are selected; an empty selection means all."""
    rows = case_rows(cases)
    return [
        case
        for case, row in zip(cases, rows, strict=True)
        if (not outcome_filter or row["Outcome"] in outcome_filter)
        and (not languages or case["language"] in languages)
    ]


def case_title(case: dict[str, Any]) -> str:
    row = case_rows([case])[0]
    parts = [case["case_id"], row["Outcome"] or "", row["Verdict"]]
    return " · ".join(part for part in parts if part)


def case_details(case: dict[str, Any]) -> str:
    """Question, expected and given answer, verdict and retrieved chunks, as escaped Markdown."""
    score = case["score"] or {}
    lines = [
        f"**Question:** {markdown_text(case['question'])}",
        f"**Expected answer:** {markdown_text(case['expected_answer'])}",
    ]
    if case["error"]:
        lines.append(f"**Error:** {markdown_text(case['error'])}")
    else:
        lines.append(f"**Answer:** {markdown_text(case['answer'] or '')}")
    if assessment := score.get("assessment"):
        note = f" – {markdown_text(assessment['note'])}" if assessment.get("note") else ""
        lines.append(
            f"**Verdict:** {assessment['verdict']} by {markdown_text(assessment['assessor'])} "
            f"({assessor_kind(assessment['assessor'])}){note}"
        )
    if case["retrieved"]:
        lines.append("**Retrieved chunks** (rank, document, PDF pages):")
        for chunk in case["retrieved"]:
            flags = [name for name in ("in_context", "cited") if chunk[name]]
            flags = [FLAG_LABELS[name] for name in flags]
            pages = ", ".join(map(str, chunk["pages"]))
            suffix = f" – {', '.join(flags)}" if flags else ""
            lines.append(f"{chunk['rank']}. {markdown_text(chunk['document'])}, p. {pages}{suffix}")
    return "\n\n".join(lines)
