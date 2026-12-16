"""The evaluation view: run table, run summary, case table, filters and case details."""

import hashlib
import json
from pathlib import Path

import pytest
from helpers import evaluation_setup, run_eval
from streamlit.testing.v1 import AppTest

from docugraph.evaluation.results import RunStore
from docugraph.evaluation.run import write_run
from docugraph.ui.client import ApiClient, ApiError
from docugraph.ui.runs import case_details, case_rows, filter_cases, run_rows

PAGE = Path(__file__).resolve().parents[1] / "src" / "docugraph" / "ui" / "evaluation.py"


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """A real run record as the API returns it, with one model-based verdict."""
    tmp = tmp_path_factory.mktemp("evaluation")
    setup = evaluation_setup(tmp)
    assessment = {"case_id": "X01", "answer": "The cable is blue.", "verdict": "partial"}
    assessment["dataset_sha256"] = hashlib.sha256(setup["set"].read_bytes()).hexdigest()
    (tmp / "assessments.json").write_text(
        json.dumps([{**assessment, "assessor": "claude-code", "note": "Misses *why*."}]),
        encoding="utf-8",
    )
    write_run(run_eval(setup), tmp / "runs")
    store = RunStore(tmp / "runs")
    (overview,) = store.list_runs()
    record = store.get_run(overview.run_id)
    setup["close"]()
    return overview.model_dump(mode="json"), record.model_dump(mode="json")


class FakeRunsApi:
    def __init__(self, runs=(), record=None, error=None):
        self.runs, self.record, self.error = list(runs), record, error

    def list_runs(self):
        if self.error:
            raise self.error
        return self.runs

    def get_run(self, run_id):
        return self.record

    def run_cases_csv(self, run_id):
        return b"run_id,case_id\n"


@pytest.fixture
def page(monkeypatch):
    def run(fake) -> AppTest:
        monkeypatch.setattr(ApiClient, "for_url", classmethod(lambda cls, url: fake))
        return AppTest.from_file(str(PAGE), default_timeout=30).run()

    return run


def test_run_rows_show_configuration_and_results(stored):
    overview, _ = stored
    (row,) = run_rows([overview])
    assert row["Run"] == overview["run_id"]
    assert row["Cases"] == "3"
    assert row["Answer model"] == overview["config"]["answer_model"]
    assert (row["Recall@1"], row["MRR"]) == ("100%", "1.00")
    assert row["Pending"] == 1  # X01-DE
    assert row["Assessments"] == "0 manual, 1 model-based"
    subset = run_rows([{**overview, "case_filter": ["X01"], "git_dirty": True}])[0]
    assert subset["Cases"] == "3 (subset)" and subset["Commit"].endswith("(changed)")


def test_case_rows_label_model_based_verdicts(stored):
    _, record = stored
    rows = {row["Case"]: row for row in case_rows(record["cases"])}
    assert rows["X01"]["Outcome"] == "partial"
    assert rows["X01"]["Verdict"] == "partial (model-based)"
    assert rows["X01"]["Evidence ranks"] == "1"
    assert rows["X02"]["Outcome"] == "answered_unanswerable"
    assert rows["X02"]["Evidence given to model"] == ""


def test_filters_by_outcome_and_language(stored):
    _, record = stored
    cases = record["cases"]
    assert [c["case_id"] for c in filter_cases(cases, ["partial"], [])] == ["X01"]
    assert [c["case_id"] for c in filter_cases(cases, [], ["de"])] == ["X01-DE"]
    assert len(filter_cases(cases, [], [])) == 3


def test_case_details_show_expected_answer_verdict_and_chunks_escaped(stored):
    _, record = stored
    case = {**record["cases"][0], "answer": "Use *this* [link](http://x)"}
    text = case_details(case)
    assert "**Expected answer:** The blue one\\." in text
    assert r"Use \*this\* \[link\]\(http\://x\)" in text
    assert r"partial by claude\-code (model-based) – Misses \*why\*\." in text
    assert "1. manual\\-en, p. 2 – given to the model, cited" in text


def test_page_shows_runs_summary_cases_and_details(page, stored):
    overview, record = stored
    app = page(FakeRunsApi([overview], record))

    assert not app.exception
    assert app.dataframe[0].value["Run"][0] == overview["run_id"]
    assert [m.label for m in app.metric][:2] == ["Recall@5", "MRR"]
    assert list(app.dataframe[1].value["Case"]) == ["X01", "X02", "X01-DE"]
    assert "not manual assessments" in app.caption[0].value
    titles = [e.label for e in app.expander]
    assert any("X01 · partial · partial \\(model\\-based\\)" in t for t in titles)


def test_page_filters_the_case_table(page, stored):
    overview, record = stored
    app = page(FakeRunsApi([overview], record))
    app.multiselect[0].select("answered_unanswerable").run()

    assert list(app.dataframe[1].value["Case"]) == ["X02"]


def test_page_without_runs_names_the_command(page):
    app = page(FakeRunsApi())
    assert "uv run python -m docugraph.evaluation.run" in app.info[0].value


def test_page_reports_an_unreachable_backend(page):
    app = page(FakeRunsApi(error=ApiError("The backend API is not reachable", "api_unreachable")))
    assert "Could not load the runs" in app.error[0].value
    assert not app.dataframe
