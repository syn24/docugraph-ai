import importlib
import json
from pathlib import Path

import pytest
from fastapi import FastAPI

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def launch() -> dict:
    return json.loads((ROOT / ".vscode" / "launch.json").read_text("utf-8"))


@pytest.fixture(scope="module")
def configurations(launch) -> dict[str, dict]:
    return {configuration["name"]: configuration for configuration in launch["configurations"]}


def command(configuration: dict) -> str:
    return " ".join([configuration["module"], *configuration["args"]])


def test_configurations_run_from_the_project_folder(configurations):
    # Settings read `.env` from the working directory.
    for name, configuration in configurations.items():
        assert configuration["type"] == "debugpy", name
        assert configuration["cwd"] == "${workspaceFolder}", name


def test_backend_configuration_starts_the_fastapi_app(configurations):
    backend = configurations["Backend API"]
    module_name, attribute = backend["args"][0].split(":")

    assert backend["module"] == "uvicorn"
    assert isinstance(getattr(importlib.import_module(module_name), attribute), FastAPI)


def test_ui_configuration_runs_the_streamlit_page(configurations):
    ui = configurations["Streamlit UI"]

    assert ui["module"] == "streamlit"
    assert ui["args"][0] == "run"
    assert (ROOT / ui["args"][1]).is_file()


def test_compound_starts_backend_and_ui_together(launch, configurations):
    (compound,) = launch["compounds"]

    assert compound["configurations"] == ["Backend API", "Streamlit UI"]
    assert compound["stopAll"] is True


def test_readme_documents_the_same_commands(configurations):
    readme = (ROOT / "README.md").read_text("utf-8")

    for configuration in configurations.values():
        assert f"uv run {command(configuration)}" in readme, configuration["name"]
