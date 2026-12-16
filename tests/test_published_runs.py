"""The published run records load, match the current datasets and are fully assessed."""

import hashlib
import json
import os
import re
from pathlib import Path

import pytest

from docugraph.evaluation.results import RunStore
from docugraph.evaluation.scoring import Outcome

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "evaluation" / "runs"
RUN_DIRS = sorted(path.parent for path in RUNS_DIR.glob("*/run.json"))
DOCS = [ROOT / "evaluation" / "README.md", ROOT / "docs" / "measurements.md"]


def test_published_runs_exist():
    assert len(RUN_DIRS) == 5
    assert {path.name.split("-", 1)[1] for path in RUN_DIRS} == {"development", "held-out"}


@pytest.fixture(scope="module")
def records():
    # Assessment and dataset paths in a record are relative to the repository root.
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        store = RunStore(RUNS_DIR)
        overviews = store.list_runs()
        loaded = {overview.run_id: store.get_run(overview.run_id) for overview in overviews}
    finally:
        os.chdir(cwd)
    return loaded


def test_every_record_is_readable_by_the_evaluation_view(records):
    assert sorted(records) == [path.name for path in RUN_DIRS]


@pytest.mark.parametrize("run_dir", RUN_DIRS, ids=lambda path: path.name)
def test_record_matches_current_dataset_and_a_clean_commit(run_dir, records):
    record = records[run_dir.name]
    dataset = (ROOT / record.eval_set).read_bytes()

    assert record.eval_set_sha256 == hashlib.sha256(dataset).hexdigest()
    assert re.fullmatch(r"[0-9a-f]{40}", record.git_commit)
    assert record.git_dirty is False
    assert record.errors == []
    assert (run_dir / "cases.csv").is_file()


@pytest.mark.parametrize("run_dir", RUN_DIRS, ids=lambda path: path.name)
def test_every_answer_has_a_manual_verdict(run_dir, records):
    record = records[run_dir.name]
    scores = [case.score for case in record.cases]

    assert all(score is not None for score in scores)
    assert not [s for s in scores if s.outcome == Outcome.PENDING]
    assert record.score_summary.model_based_assessments == 0


@pytest.mark.parametrize("run_dir", RUN_DIRS, ids=lambda path: path.name)
def test_record_holds_no_local_paths(run_dir):
    text = (run_dir / "run.json").read_text("utf-8")

    # A Windows path appears JSON-escaped (D:\\data); an answer's escaped newline must not match.
    assert not re.search(r"\b[A-Za-z]:(\\\\|/)|Users\\\\|/home/", text)
    json.loads(text)


@pytest.mark.parametrize("run_dir", RUN_DIRS, ids=lambda path: path.name)
def test_documentation_names_every_published_run(run_dir):
    assert any(run_dir.name in doc.read_text("utf-8") for doc in DOCS)
