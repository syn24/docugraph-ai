"""The checks of the scripted demo (`examples/demo.py`); the browser run is in test_gui.py."""

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_demo():
    spec = importlib.util.spec_from_file_location("demo", ROOT / "examples" / "demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


demo = load_demo()
DOC = "ap-20-air-purifier-manual.pdf"
ANSWERED = "Answered from the cited passages. Check them: a citation shows where..."


@pytest.mark.parametrize(
    ("title", "pages"),
    [
        (f"[S1] · {DOC} · PDF page 4 · 4.2 Replacing the filter", {4}),
        (f"[S2] · {DOC} · PDF pages 4–5 · Specifications", {4, 5}),
        (f"[S3] · {DOC} · PDF pages 2, 4–5", {2, 4, 5}),
        (f"[S4] · {DOC} · PDF page unknown", set()),
    ],
)
def test_cited_pages_reads_the_page_label_of_a_source_title(title, pages):
    assert demo.cited_pages(title) == pages


def test_answer_text_is_between_the_notice_and_the_sources():
    main = (
        "Question\nAsk\nQuestion: How heavy?\n"
        f"{ANSWERED}\nIt weighs 4.6 kg.\nSources\nPDF pages count...\n"
        f"[S1] · {DOC} · PDF page 5\nSearch 1.0 s · answer 1.4 s with qwen3.5:4b"
    )
    assert demo.answer_text(main, ANSWERED) == "It weighs 4.6 kg."
    assert demo.answer_text("Search 1.0 s", "Missing notice") == ""


def answered(answer, *titles):
    return demo.Observed(ANSWERED, answer, list(titles))


def test_a_matching_answer_has_no_problems():
    case = demo.DemoCase("Wie schwer?", 5, (r"4[.,]6\s*kg",))
    observed = answered("Er wiegt 4,6 kg.", f"[S1] · {DOC} · PDF pages 4–5 · Specifications")
    assert demo.problems(case, observed, DOC) == []


def test_missing_values_wrong_pages_and_other_documents_are_reported():
    case = demo.DemoCase("Noise?", 5, (r"50\s*dB",))
    observed = answered(
        "It is 46 dB(A).",
        f"[S1] · {DOC} · PDF page 4",
        "[S2] · other-manual.pdf · PDF page 5",
    )
    assert demo.problems(case, observed, DOC) == [
        "answer lacks '50\\\\s*dB'",
        f"no source on PDF page 5 of {DOC} (cited: 4)",
    ]


def test_an_unverified_answer_fails_an_answered_case():
    case = demo.DemoCase("Noise?", 5, ())
    observed = demo.Observed(
        "Not verified: it cites no source. Check it...", "50 dB", [f"[S1] · {DOC} · PDF page 5"]
    )
    assert demo.problems(case, observed, DOC) == [
        "expected a verified answer, got: Not verified: it cites no source. Check it..."
    ]


def test_a_knowledge_gap_must_not_answer_or_cite():
    case = demo.DemoCase("Price?", None)
    gap = demo.Observed("The sources do not contain the answer. ...", "", [])
    assert demo.problems(case, gap, DOC) == []
    guess = answered("It costs 199 EUR.", f"[S1] · {DOC} · PDF page 5")
    assert demo.problems(case, guess, DOC) == [
        "expected a knowledge gap, got an answer",
        "a knowledge gap must not cite sources",
    ]


def test_demo_cases_are_the_documented_demo_questions():
    readme = (ROOT / "examples" / "README.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| ([^|]+?) \| [^|]+ \| ([^|]+?) \|$", readme, re.MULTILINE)
    documented = {q: page for q, page in rows if q not in ("Question", "---")}
    assert {c.question: str(c.page) if c.page else "–" for c in demo.CASES} == documented
    assert demo.DEMO_PDF.is_file()


def test_main_returns_1_when_a_check_fails(monkeypatch, tmp_path):
    calls = {}

    def fake_run(ui_url, **kwargs):
        calls.update(kwargs, ui_url=ui_url)
        return False

    monkeypatch.setattr(demo, "run_demo", fake_run)
    assert demo.main(["--ui-url", "http://ui", "--record", str(tmp_path)]) == 1
    assert calls["ui_url"] == "http://ui"
    assert calls["record_dir"] == tmp_path
    assert calls["pause_s"] == 4.0  # answers stay visible in a recording by default
