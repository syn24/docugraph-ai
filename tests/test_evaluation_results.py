"""Stored runs: listing, re-scoring with current assessments, CSV export and the API."""

import csv
import hashlib
import io
import json

import pytest
from helpers import FakeBackend, evaluation_setup, run_eval

from docugraph.evaluation.results import (
    CSV_COLUMNS,
    RunNotFoundError,
    RunStore,
    cases_csv,
    rescore,
)
from docugraph.evaluation.run import RunRecord, write_run
from docugraph.evaluation.scoring import Outcome

CORRECT_X01 = {
    "case_id": "X01",
    "answer": "The cable is blue.",
    "verdict": "correct",
    "assessor": "claude-code",
}


@pytest.fixture
def setup(tmp_path):
    current = evaluation_setup(tmp_path)
    yield current
    current["close"]()


def assess(setup, *assessments) -> None:
    path = setup["tmp"] / "assessments.json"
    version = hashlib.sha256(setup["set"].read_bytes()).hexdigest()
    path.write_text(
        json.dumps([{**assessment, "dataset_sha256": version} for assessment in assessments]),
        encoding="utf-8",
    )


def x01(record):
    return next(case for case in record.cases if case.case_id == "X01")


def test_rescore_applies_assessments_added_after_the_run(setup):
    record = run_eval(setup)
    assert x01(record).score.outcome is Outcome.PENDING

    assess(setup, CORRECT_X01)
    rescored = rescore(record)

    assert x01(rescored).score.outcome is Outcome.CORRECT
    assert rescored.score_summary.model_based_assessments == 1
    assert rescored.score_summary.outcomes[Outcome.PENDING] == 1  # X01-DE not assessed
    assert rescored.retrieval_summary == record.retrieval_summary


@pytest.mark.parametrize("change", ["question", "expected_answer", "evidence", "document"])
def test_dataset_changes_require_new_verdicts_and_preserve_historical_results(setup, change):
    assess(setup, CORRECT_X01)
    original = run_eval(setup)
    data = json.loads(setup["set"].read_text(encoding="utf-8"))
    case = data["cases"][0]
    if change in {"question", "expected_answer"}:
        case[change] = "A changed question or reference answer."
    elif change == "evidence":
        case["evidence"][0]["any_of"][0]["quote"] = "power cable"
    else:
        # Change the pinned PDF version, keeping the fake extractor's readable content.
        path = setup["manuals"] / data["documents"][0]["file"]
        path.write_bytes(path.read_bytes() + b"\n% revised edition\n")
        data["documents"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    setup["set"].write_text(json.dumps(data), encoding="utf-8")
    revised = run_eval(setup)
    assert x01(revised).answer == x01(original).answer
    assert x01(revised).score.outcome is Outcome.PENDING
    assert x01(rescore(original)).score.outcome is Outcome.CORRECT
    assert x01(rescore(revised)).score.outcome is Outcome.PENDING

    # An opposite verdict for the new version must not change the original run.
    new_verdict = {**CORRECT_X01, "verdict": "wrong", "dataset_sha256": revised.eval_set_sha256}
    path = setup["tmp"] / "assessments.json"
    items = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps([*items, new_verdict]), encoding="utf-8")
    assert x01(rescore(original)).score.outcome is Outcome.CORRECT
    assert x01(rescore(revised)).score.outcome is Outcome.WRONG


def test_run_store_lists_runs_newest_first_and_skips_unreadable_records(setup):
    runs = setup["tmp"] / "runs"
    first = run_eval(setup)
    second = run_eval(setup).model_copy(update={"run_id": "29991231T235959Z-development"})
    write_run(first, runs)
    write_run(second, runs)
    (runs / "20000101T000000Z-development").mkdir()
    (runs / "20000101T000000Z-development" / "run.json").write_text("{}", encoding="utf-8")

    overviews = RunStore(runs).list_runs()

    assert [o.run_id for o in overviews] == [second.run_id, first.run_id]
    assert overviews[0].cases == 3
    assert overviews[0].config.answer_model == first.config.answer_model
    assert RunStore(setup["tmp"] / "missing").list_runs() == []


def test_run_store_gets_one_run_scored_with_current_assessments(setup):
    runs = setup["tmp"] / "runs"
    record = run_eval(setup)
    write_run(record, runs)
    assess(setup, CORRECT_X01)

    loaded = RunStore(runs).get_run(record.run_id)

    assert x01(loaded).score.outcome is Outcome.CORRECT


@pytest.mark.parametrize("run_id", ["unknown", "..", "../runs", "20000101T000000Z-development"])
def test_unknown_or_unsafe_run_ids_are_not_found(setup, run_id):
    runs = setup["tmp"] / "runs"
    write_run(run_eval(setup), runs)
    with pytest.raises(RunNotFoundError):
        RunStore(runs).get_run(run_id)


def test_cases_csv_has_one_row_per_case_with_scores_and_texts(setup):
    assess(setup, CORRECT_X01)
    record = run_eval(setup)

    rows = list(csv.DictReader(io.StringIO(cases_csv(record))))

    assert list(rows[0]) == CSV_COLUMNS
    assert [row["case_id"] for row in rows] == ["X01", "X02", "X01-DE"]
    first = rows[0]
    assert (first["outcome"], first["verdict"], first["assessor"]) == (
        "correct",
        "correct",
        "claude-code",
    )
    assert first["recall@1"] == "1.0" and first["complete@5"] == "True"
    assert first["cited_pages"] == "manual-en p. 2"
    assert first["expected_answer"] == "The blue one."
    assert (first["passes"], first["decisions"]) == ("1", "")
    assert first["search_queries"] == record.cases[0].question
    unanswerable = rows[1]
    assert unanswerable["recall@1"] == "" and unanswerable["outcome"] == "answered_unanswerable"


def test_write_run_adds_a_spreadsheet_friendly_csv(setup):
    path = write_run(run_eval(setup), setup["tmp"] / "runs")
    content = (path.parent / "cases.csv").read_bytes()
    assert content.startswith(b"\xef\xbb\xbf")  # byte order mark: spreadsheets read UTF-8
    stored = RunRecord.model_validate_json(path.read_text(encoding="utf-8"))
    assert content.decode("utf-8-sig") == cases_csv(stored)


# --- API -----------------------------------------------------------------------------


@pytest.fixture
def api(setup, tmp_path):
    runs = tmp_path / "runs"
    record = run_eval(setup)
    write_run(record, runs)
    backend = FakeBackend(tmp_path / "api")
    backend.settings = backend.settings.model_copy(update={"runs_dir": runs})
    with backend.client() as client:
        yield client, record
    backend.close()


def test_api_lists_runs_with_summaries(api):
    client, record = api
    response = client.get("/evaluation/runs")
    assert response.status_code == 200
    (overview,) = response.json()
    assert overview["run_id"] == record.run_id
    assert overview["retrieval_summary"]["recall_at"]["1"] == 1.0
    assert overview["score_summary"]["outcomes"]["answered_unanswerable"] == 1


def test_api_returns_one_run_and_its_csv(api, setup):
    client, record = api
    assess(setup, CORRECT_X01)

    run = client.get(f"/evaluation/runs/{record.run_id}").json()
    assert run["cases"][0]["score"]["outcome"] == "correct"

    response = client.get(f"/evaluation/runs/{record.run_id}/cases.csv")
    assert response.headers["content-type"] == "text/csv; charset=utf-8"
    assert f"{record.run_id}-cases.csv" in response.headers["content-disposition"]
    assert response.content.startswith(b"\xef\xbb\xbf")
    assert response.text.lstrip("﻿").startswith("run_id,case_id,")


def test_api_reports_an_unknown_run(api):
    client, _ = api
    for path in ("/evaluation/runs/unknown", "/evaluation/runs/unknown/cases.csv"):
        response = client.get(path)
        assert response.status_code == 404
        assert response.json()["code"] == "run_not_found"
