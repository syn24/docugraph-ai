"""Scripted demo: import the demo manual in the running UI, ask four questions, check the answers.

Start Qdrant, Ollama, the API and the UI first (see docs/demo.md), then run from the project folder:

    uv run python examples/demo.py
    uv run python examples/demo.py --record work/demo-video   # also record a silent video

Each step is checked against the real application: the answer status, key values in the answer
text and the PDF page of a cited source. The exit code is 1 if any check fails. The checks only
look for expected values; they do not judge the whole answer, so read it in the browser too.
"""

import argparse
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from playwright.sync_api import Browser, Locator, Page, expect, sync_playwright
from playwright.sync_api import Error as PlaywrightError

DEMO_PDF = Path(__file__).with_name("ap-20-air-purifier-manual.pdf")
DEFAULT_UI_URL = "http://localhost:8501"
ANSWERED_NOTICE = "Answered from the cited passages"
UNVERIFIED_NOTICE = "Not verified"
_PAGES = re.compile(r"PDF pages? ([\d–, ]+)")


@dataclass(frozen=True)
class DemoCase:
    """One demo question; `page` is None for a knowledge gap, which must cite no source."""

    question: str
    page: int | None
    # Regular expressions (case-insensitive) that the answer text must contain.
    expected: tuple[str, ...] = ()
    caption: str = ""


CASES = (
    DemoCase(
        "How do I replace the filter?",
        4,
        (r"F-20", r"rear cover", r"Timer"),
        "A procedure: the answer lists the steps and cites PDF page 4",
    ),
    DemoCase(
        "What is the noise level of the AP-20 Plus at speed 3?",
        5,
        (r"50\s*dB",),
        "A value from a table that compares two models",
    ),
    DemoCase(
        "Wie schwer ist der AP-20 Plus?",
        5,
        (r"4[.,]6\s*kg",),
        "A German question about the English manual is answered in German",
    ),
    DemoCase(
        "How much does the AP-20 Plus cost?",
        None,
        (),
        "Not in the manual: the answer is a knowledge gap, not a guess",
    ),
)


@dataclass
class Observed:
    """What the page showed for one question."""

    notice: str
    answer: str
    source_titles: list[str] = field(default_factory=list)


def cited_pages(title: str) -> set[int]:
    """PDF page positions in a source title, e.g. "PDF pages 4–5" gives {4, 5}."""
    match = _PAGES.search(title)
    if not match:
        return set()
    pages: set[int] = set()
    for part in match.group(1).split(","):
        bounds = [int(number) for number in part.strip().split("–") if number]
        if bounds:
            pages.update(range(bounds[0], bounds[-1] + 1))
    return pages


def answer_text(main_text: str, notice: str) -> str:
    """The answer between the status notice and the sources (or the run details)."""
    _, found, rest = main_text.partition(notice)
    if not found:
        return ""
    for end in ("\nSources\n", "\nSearch "):
        rest = rest.split(end, 1)[0]
    return rest.strip()


def problems(case: DemoCase, observed: Observed, document: str) -> list[str]:
    """Why the observed result does not match the case; empty if it does."""
    found = []
    if case.page is None:
        if observed.notice.startswith((ANSWERED_NOTICE, UNVERIFIED_NOTICE)):
            found.append("expected a knowledge gap, got an answer")
        if observed.source_titles:
            found.append("a knowledge gap must not cite sources")
        return found
    if not observed.notice.startswith(ANSWERED_NOTICE):
        found.append(f"expected a verified answer, got: {observed.notice or 'no notice'}")
    for pattern in case.expected:
        if not re.search(pattern, observed.answer, re.IGNORECASE):
            found.append(f"answer lacks {pattern!r}")
    pages = set().union(*(cited_pages(t) for t in observed.source_titles if document in t))
    if case.page not in pages:
        cited = ", ".join(str(page) for page in sorted(pages)) or "none"
        found.append(f"no source on PDF page {case.page} of {document} (cited: {cited})")
    return found


def show_caption(page: Page, text: str) -> None:
    """A caption bar for the silent video, outside the Streamlit root so reruns keep it."""
    page.evaluate(
        """text => {
            let bar = document.getElementById('demo-caption');
            if (!bar) {
                bar = document.createElement('div');
                bar.id = 'demo-caption';
                bar.style.cssText = 'position:fixed;left:0;right:0;bottom:0;z-index:999999;' +
                    'padding:10px 24px;background:rgba(20,20,30,.85);color:#fff;' +
                    'font:600 18px sans-serif;text-align:center';
                document.body.appendChild(bar);
            }
            bar.textContent = text;
        }""",
        text,
    )


class Demo:
    def __init__(self, page: Page, timeout_ms: int, captions: bool, typing_delay_ms: int) -> None:
        self.page = page
        self.timeout_ms = timeout_ms
        self.captions = captions
        self.typing_delay_ms = typing_delay_ms
        self.sidebar = page.get_by_test_id("stSidebar")
        self.main = page.get_by_test_id("stMain")

    def caption(self, text: str) -> None:
        if self.captions:
            show_caption(self.page, text)

    def open(self, url: str) -> None:
        self.page.goto(url)
        lists = self.sidebar.get_by_test_id("stCheckbox").or_(
            self.sidebar.get_by_text("No documents yet")
        )
        try:
            expect(lists.first).to_be_visible(timeout=60_000)
        except AssertionError:
            raise RuntimeError(
                f"The UI at {url} shows no document list; is the API running? "
                f"Sidebar: {self.sidebar.inner_text()!r}"
            ) from None

    def entry(self, document: str) -> Locator:
        return self.sidebar.get_by_test_id("stCheckbox").filter(has_text=document)

    def import_document(self, pdf: Path) -> str:
        """Import the PDF unless it is already in the list; return what happened."""
        if self.entry(pdf.name).count():
            return "already imported"
        self.caption("Import the demo manual (a five-page PDF)")
        self.sidebar.locator("input[type=file]").set_input_files(pdf)
        self.sidebar.get_by_role("button", name="Import").click()
        failed = self.sidebar.get_by_text(f"Failed · {pdf.name}")
        expect(self.entry(pdf.name).or_(failed).first).to_be_visible(timeout=self.timeout_ms)
        if failed.count():
            raise RuntimeError(f"The import failed: {self.sidebar.inner_text()}")
        return "imported"

    def select_only(self, document: str) -> None:
        """Search only the demo manual, even if other documents are imported."""
        boxes = self.sidebar.get_by_test_id("stCheckbox")
        for index in range(boxes.count()):
            box = boxes.nth(index)
            wanted = document in box.inner_text()
            checkbox = box.get_by_role("checkbox")
            if checkbox.is_checked() != wanted:
                box.locator("label").click()
                if wanted:
                    expect(checkbox).to_be_checked()
                else:
                    expect(checkbox).not_to_be_checked()

    def ask(self, case: DemoCase, document: str) -> Observed:
        self.caption(case.caption or case.question)
        field_ = self.main.get_by_label("Question")
        field_.fill("")
        # No spelling marks under the typed question in the video.
        field_.evaluate("element => { element.spellcheck = false; }")
        field_.press_sequentially(case.question, delay=self.typing_delay_ms)
        self.main.get_by_role("button", name="Ask").click()
        expect(self.main.get_by_text(f"Question: {case.question}", exact=True)).to_be_visible(
            timeout=self.timeout_ms
        )
        notice = self.main.get_by_test_id("stAlert").last.inner_text().strip()
        expanders = self.main.get_by_test_id("stExpander")
        titles = [
            expanders.nth(i).locator("summary").inner_text().strip()
            for i in range(expanders.count())
        ]
        return Observed(notice, answer_text(self.main.inner_text(), notice), titles)

    def show_source(self, case: DemoCase, document: str) -> None:
        """Open the source on the expected page, to compare the passage with the answer."""
        expanders = self.main.get_by_test_id("stExpander")
        for index in range(expanders.count()):
            title = expanders.nth(index).locator("summary").inner_text()
            if case.page in cited_pages(title) and document in title:
                expanders.nth(index).locator("summary").click()
                # Its title is already in view, so Playwright would not scroll to the passage.
                expanders.nth(index).evaluate(
                    "element => element.scrollIntoView({block: 'center', behavior: 'smooth'})"
                )
                return


def run_demo(
    ui_url: str,
    pdf: Path = DEMO_PDF,
    cases: Sequence[DemoCase] = CASES,
    *,
    headed: bool = False,
    record_dir: Path | None = None,
    timeout_s: float = 300.0,
    pause_s: float = 0.0,
    report: Callable[[str], None] = print,
    browser: Browser | None = None,
) -> bool:
    """Run the demo in a browser against the running UI; True if every check passed.

    Without `browser`, it starts Chrome (or Playwright's Chromium) and closes it afterwards.
    """
    if browser is None:
        with sync_playwright() as playwright:
            try:
                own = playwright.chromium.launch(channel="chrome", headless=not headed)
            except PlaywrightError:
                own = playwright.chromium.launch(headless=not headed)
            try:
                return run_demo(
                    ui_url,
                    pdf,
                    cases,
                    headed=headed,
                    record_dir=record_dir,
                    timeout_s=timeout_s,
                    pause_s=pause_s,
                    report=report,
                    browser=own,
                )
            finally:
                own.close()

    passed = True
    size = {"width": 1280, "height": 800}
    context = browser.new_context(
        viewport=size,
        record_video_dir=str(record_dir) if record_dir else None,
        record_video_size=size if record_dir else None,
    )
    page = context.new_page()
    demo = Demo(
        page,
        timeout_ms=int(timeout_s * 1000),
        captions=record_dir is not None,
        typing_delay_ms=40 if record_dir or headed else 0,
    )
    try:
        demo.open(ui_url)
        report(f"Import {pdf.name}: {demo.import_document(pdf)}")
        demo.select_only(pdf.name)
        for case in cases:
            observed = demo.ask(case, pdf.name)
            found = problems(case, observed, pdf.name)
            passed = passed and not found
            report(f"{'PASS' if not found else 'FAIL'}  {case.question}")
            for problem in found:
                report(f"      {problem}")
            page.wait_for_timeout(pause_s * 500)
            demo.show_source(case, pdf.name)
            page.wait_for_timeout(pause_s * 500)
        demo.caption("Everything runs locally: no paid API, no document leaves the machine")
        page.wait_for_timeout(pause_s * 1000)
    finally:
        context.close()  # saves the video
    if record_dir:
        report(f"Video saved in {record_dir}")
    return passed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ui-url", default=DEFAULT_UI_URL, help="URL of the running UI")
    parser.add_argument("--headed", action="store_true", help="show the browser window")
    parser.add_argument(
        "--record", type=Path, metavar="DIR", help="record a silent video (WebM) into DIR"
    )
    parser.add_argument(
        "--timeout", type=float, default=300.0, help="seconds to wait for an import or an answer"
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=None,
        help="seconds to show each answer (default: 4 when recording)",
    )
    args = parser.parse_args(argv)
    pause = args.pause if args.pause is not None else (4.0 if args.record else 0.0)
    ok = run_demo(
        args.ui_url,
        headed=args.headed,
        record_dir=args.record,
        timeout_s=args.timeout,
        pause_s=pause,
    )
    print("Demo passed." if ok else "Demo failed: see the checks above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
