"""Relative links in the documentation point to existing files and headings."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = [
    ROOT / "README.md",
    ROOT / "evaluation" / "README.md",
    ROOT / "examples" / "README.md",
    *sorted((ROOT / "docs").rglob("*.md")),
]
# Inline Markdown links and images: [text](target) or ![alt](target).
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
FENCE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)


def anchor(heading: str) -> str:
    """GitHub's anchor for a heading: lowercase, punctuation removed, spaces as hyphens."""
    text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return text.replace(" ", "-")


def anchors(path: Path) -> set[str]:
    text = FENCE.sub("", path.read_text("utf-8"))
    return {anchor(m) for m in re.findall(r"^#+ (.+)$", text, re.MULTILINE)}


def links(path: Path) -> list[str]:
    return LINK.findall(FENCE.sub("", path.read_text("utf-8")))


def test_anchor_follows_github_rules():
    assert anchor("Step 9 Comparison (2026-10-13)") == "step-9-comparison-2026-10-13"
    assert anchor("Baseline (2026-10-08, verified dataset)") == (
        "baseline-2026-10-08-verified-dataset"
    )


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(document):
    broken = []
    for target in links(document):
        if re.match(r"[a-z]+:", target):  # http(s), mailto: not checked offline
            continue
        file_part, _, fragment = target.partition("#")
        path = (document.parent / file_part).resolve() if file_part else document
        if not path.exists():
            broken.append(f"{target}: file not found")
        elif fragment and path.suffix == ".md" and fragment not in anchors(path):
            broken.append(f"{target}: heading not found")
    assert not broken, broken


def test_readme_shows_the_versioned_screenshots():
    images = [t for t in links(ROOT / "README.md") if t.endswith(".png")]

    assert images, "the README front page should show a screenshot"
    assert all(t.startswith("docs/images/") for t in images)


def test_readme_links_the_versioned_demo_clip():
    clips = [t for t in links(ROOT / "README.md") if t.endswith(".mp4")]

    assert clips == ["docs/media/docugraph-demo.mp4"]
    # Every recorded version stays in the Git history, so keep the clip small.
    assert (ROOT / clips[0]).stat().st_size < 5 * 1024 * 1024


def test_readme_plays_the_uploaded_demo_clip():
    # GitHub shows a player only for its own upload URL standing alone on a line.
    lines = (ROOT / "README.md").read_text("utf-8").splitlines()
    uploads = [line for line in lines if "github.com/user-attachments/assets/" in line]

    assert len(uploads) == 1
    assert re.fullmatch(r"https://github\.com/user-attachments/assets/[0-9a-f-]{36}", uploads[0])
