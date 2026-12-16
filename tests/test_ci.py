"""The GitHub Actions workflow runs lint and the CPU tests, never the local-only test groups."""

import re
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text("utf-8"))


@pytest.fixture(scope="module")
def steps(workflow) -> list[dict]:
    return workflow["jobs"]["checks"]["steps"]


def commands(steps) -> list[str]:
    return [step["run"] for step in steps if "run" in step]


def test_actions_are_pinned_to_a_commit(steps):
    # A tag can be moved to other code; a full commit SHA cannot.
    for step in steps:
        if "uses" in step:
            assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", step["uses"]), step["uses"]


def test_lint_format_and_tests_run_on_the_locked_environment(steps):
    assert commands(steps) == [
        "uv sync --locked",
        "uv run ruff check .",
        "uv run ruff format --check .",
        "uv run pytest",
    ]


def test_tests_needing_models_services_or_a_browser_stay_local():
    # CI runs plain `uv run pytest`, so the default selection decides what runs there.
    options = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["tool"]["pytest"]
    assert "-m 'not integration and not gui'" in options["ini_options"]["addopts"]


def test_linux_runs_everywhere_and_windows_only_on_main(workflow):
    # yaml reads the key `on` as True (YAML 1.1).
    assert set(workflow[True]) == {"push", "pull_request"}
    matrix = workflow["jobs"]["checks"]["strategy"]["matrix"]["os"]
    linux_only = matrix.split("||")[1]
    assert "github.ref == 'refs/heads/main'" in matrix
    assert '"ubuntu-latest", "windows-latest"' in matrix
    assert "ubuntu-latest" in linux_only and "windows" not in linux_only


def test_workflow_can_only_read_the_repository(workflow):
    assert workflow["permissions"] == {"contents": "read"}
