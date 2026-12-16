"""The versioned evaluation sets: structure, agreement with the verified tables, PDF quotes."""

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from docugraph.evaluation.dataset import EvalSet, load_eval_set, normalize_text
from docugraph.evaluation.scoring import AnswerAssessment, load_assessments

ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "evaluation"
MANUALS = ROOT / "data" / "manuals"
DEV_SET = EVALUATION / "dev-set.json"
HELD_OUT_SET = EVALUATION / "held-out" / "held-out-set.json"
DEV_ASSESSMENTS = EVALUATION / "dev-set-assessments.json"
TABLES = {
    DEV_SET: [
        "initial-questions.md",
        "initial-questions-de.md",
        "dell-questions.md",
        "dell-questions-de.md",
        "nuc-questions.md",
    ],
    HELD_OUT_SET: ["held-out/bosch-questions.md", "held-out/bosch-questions-de.md"],
}
ROW = re.compile(r"^\| ([A-Z]\d{2}(?:-DE)?) \| (.+?) \| (.+?) \| (.+) \|$")
PAGES = re.compile(r"pp?\. (\d+)(?:–(\d+))?")


def table_rows(set_path: Path) -> dict[str, tuple[str, str, str]]:
    rows = {}
    for name in TABLES[set_path]:
        for line in (EVALUATION / name).read_text(encoding="utf-8").splitlines():
            if match := ROW.match(line):
                rows[match.group(1)] = match.group(2, 3, 4)
    return rows


def locator_pages(locator: str) -> set[int]:
    pages = set()
    for first, last in PAGES.findall(locator):
        pages.update(range(int(first), int(last or first) + 1))
    return pages


def valid_set(**case_changes) -> dict:
    case = {
        "id": "X01",
        "pair": "X01",
        "language": "en",
        "question": "Which cable?",
        "expected_answer": "The blue one.",
        "answerable": True,
        "evidence": [{"any_of": [{"document": "doc", "page": 2, "quote": "blue cable"}]}],
        "verified": True,
    } | case_changes
    document = {"id": "doc", "file": "doc.pdf", "sha256": "0" * 64, "language": "en", "pages": 3}
    return {"split": "development", "documents": [document], "cases": [case]}


@pytest.mark.parametrize("set_path", [DEV_SET, HELD_OUT_SET], ids=["development", "held-out"])
def test_sets_match_the_verified_question_tables(set_path):
    eval_set = load_eval_set(set_path)
    rows = table_rows(set_path)

    assert {case.id for case in eval_set.cases} == set(rows)
    for case in eval_set.cases:
        question, answer, locator = rows[case.id]
        assert (case.question, case.expected_answer) == (question, answer), case.id
        # Every referenced page is one the verified table names for this case.
        pages = {passage.page for passage in [*case.passages(), *case.distractors]}
        assert pages <= locator_pages(locator), case.id


def test_split_and_held_out_documents_are_kept_apart():
    development, held_out = load_eval_set(DEV_SET), load_eval_set(HELD_OUT_SET)

    assert (development.split, held_out.split) == ("development", "held-out")
    assert all(not d.file.startswith("held-out/") for d in development.documents)
    assert all(d.file.startswith("held-out/") for d in held_out.documents)
    assert not {c.id for c in development.cases} & {c.id for c in held_out.cases}


@pytest.mark.parametrize("set_path", [DEV_SET, HELD_OUT_SET], ids=["development", "held-out"])
def test_language_versions_of_a_case_agree(set_path):
    cases = load_eval_set(set_path).cases
    by_pair: dict[str, list] = {}
    for case in cases:
        by_pair.setdefault(case.pair, []).append(case)
    for pair, versions in by_pair.items():
        assert len({case.language for case in versions}) == len(versions), pair
        assert len({case.answerable for case in versions}) == 1, pair
        assert len({tuple(case.tags) for case in versions}) == 1, pair


def test_normalize_text_removes_invisible_break_marks_and_whitespace():
    pdfium_text = "Gefrier￾fach  bleibt\r\nfrost­frei und⁠ kalt"
    assert normalize_text(pdfium_text) == "gefrierfach bleibt frostfrei und kalt"
    assert normalize_text("4 °C") == normalize_text("4 °C")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"evidence": []}, "needs evidence"),
        ({"answerable": False}, "cannot have evidence"),
        (
            {"evidence": [{"any_of": [{"document": "other", "page": 1, "quote": "abc"}]}]},
            "unknown document",
        ),
        (
            {"evidence": [{"any_of": [{"document": "doc", "page": 9, "quote": "abc"}]}]},
            "beyond doc",
        ),
        ({"evidence": [{"any_of": []}]}, "at least 1 item"),
        ({"tags": ["typo"]}, "tags"),
        ({"note": "unexpected field"}, "Extra inputs"),
    ],
)
def test_invalid_cases_are_rejected(changes, message):
    with pytest.raises(ValidationError, match=message):
        EvalSet.model_validate(valid_set(**changes))


def test_duplicate_case_ids_are_rejected():
    data = valid_set()
    data["cases"].append(data["cases"][0])
    with pytest.raises(ValidationError, match="case IDs must be unique"):
        EvalSet.model_validate(data)


@pytest.mark.parametrize("set_path", [DEV_SET, HELD_OUT_SET], ids=["development", "held-out"])
def test_quotes_are_on_their_pages_in_the_downloaded_pdfs(set_path):
    # Reads the non-versioned PDFs only (no models or services); skips on a fresh clone.
    pdfium = pytest.importorskip("pypdfium2")
    eval_set = load_eval_set(set_path)
    missing = [d.file for d in eval_set.documents if not (MANUALS / d.file).exists()]
    if missing:
        pytest.skip(f"Test PDFs not downloaded (see docs/test-documents.md): {missing}")

    pages = {}
    for document in eval_set.documents:
        path = MANUALS / document.file
        assert hashlib.sha256(path.read_bytes()).hexdigest() == document.sha256, document.id
        pdf = pdfium.PdfDocument(path)
        try:
            assert len(pdf) == document.pages, document.id
            for index in range(len(pdf)):
                text = pdf[index].get_textpage().get_text_range()
                pages[document.id, index + 1] = normalize_text(text)
        finally:
            pdf.close()
    for case in eval_set.cases:
        for passage in [*case.passages(), *case.distractors]:
            page_text = pages[passage.document, passage.page]
            assert normalize_text(passage.quote) in page_text, (case.id, passage.quote)


def test_versioned_assessments_name_answerable_development_cases():
    current = hashlib.sha256(DEV_SET.read_bytes()).hexdigest()
    load_assessments(DEV_ASSESSMENTS, current)
    items = json.loads(DEV_ASSESSMENTS.read_text(encoding="utf-8"))
    # Fails if the checkout changed the dataset's bytes (for example LF instead of CRLF), which
    # would leave every verdict pending.
    assert any(item["dataset_sha256"] == current for item in items)
    answerable = {case.id for case in load_eval_set(DEV_SET).cases if case.answerable}
    for item in items:
        assert AnswerAssessment.model_validate(item).case_id in answerable, item["case_id"]
        assert item["dataset_sha256"]


def test_formerly_ambiguous_samsung_questions_name_the_product():
    revised = {f"Q{i:02}{suffix}" for i in (1, 3, 4, 5, 7, 9) for suffix in ("", "-DE")}
    cases = {case.id: case for case in load_eval_set(DEV_SET).cases}
    for case_id in revised:
        assert "Samsung Odyssey G5" in cases[case_id].question


@pytest.mark.parametrize(
    "path", [DEV_SET, HELD_OUT_SET, DEV_ASSESSMENTS], ids=["development", "held-out", "verdicts"]
)
def test_evaluation_json_has_fixed_line_endings_on_every_checkout(path):
    git = shutil.which("git")
    if git is None or not (ROOT / ".git").exists():
        pytest.skip("not a Git checkout")
    relative = path.relative_to(ROOT).as_posix()
    result = subprocess.run(
        [git, "check-attr", "eol", "--", relative],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == f"{relative}: eol: crlf"
    data = path.read_bytes()
    crlf, lf = bytes([13, 10]), bytes([10])
    assert data.count(crlf) == data.count(lf)  # the checkout really has CRLF
