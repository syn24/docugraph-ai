"""The license file, the package metadata and the README agree."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_code_is_mit_licensed_with_a_named_holder():
    text = (ROOT / "LICENSE").read_text("utf-8")
    assert text.startswith("MIT License\n")
    assert "Copyright (c) 2026 syn24\n" in text


def test_package_metadata_names_the_license_and_ships_the_file():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]


def test_readme_links_the_license():
    assert "[MIT License](LICENSE)" in (ROOT / "README.md").read_text("utf-8")
