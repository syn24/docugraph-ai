"""Browser tests: the real Streamlit page in Chrome, against the real API with fake models.

Run with `uv run pytest -m gui`. They use the installed Chrome (or a browser installed with
`uv run playwright install chromium`) and skip when neither is available.
"""

import os
import re
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import uvicorn
from helpers import FakeBackend, reply
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page, expect, sync_playwright

from docugraph.api.app import create_app

pytestmark = [
    pytest.mark.gui,
    pytest.mark.filterwarnings("ignore:Payload indexes have no effect:UserWarning"),
]

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src" / "docugraph" / "ui" / "app.py"
PDF = b"%PDF-1.7 power manual"
TIMEOUT_MS = 20_000


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_until_up(url: str, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=1.0).status_code < 500:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.2)
    raise TimeoutError(f"{url} did not start within {timeout:.0f} s")


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(channel="chrome")
        except PlaywrightError:
            try:
                browser = playwright.chromium.launch()
            except PlaywrightError:
                pytest.skip(
                    "No browser: install Chrome or run `uv run playwright install chromium`"
                )
        yield browser
        browser.close()


@pytest.fixture
def page(browser):
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    yield page
    page.close()


@contextmanager
def serve(fake: FakeBackend, port: int):
    """The FastAPI app with fake models, served over HTTP in a background thread."""
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(fake.settings, fake.services),
            host="127.0.0.1",
            port=port,
            log_level="warning",
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    wait_until_up(f"http://127.0.0.1:{port}/documents")
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        fake.extractor.release.set()
        server.should_exit = True
        thread.join(timeout=15)
        fake.close()


@pytest.fixture
def backend(tmp_path):
    fake = FakeBackend(tmp_path)
    with serve(fake, free_port()) as url:
        yield fake, url


@pytest.fixture
def start_ui(tmp_path):
    """Start the Streamlit app as its own process, connected to the given API URL."""
    processes = []
    logs = []

    def start(api_url: str) -> str:
        port = free_port()
        env = {**os.environ, "DOCUGRAPH_API_URL": api_url}
        command = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(APP),
            "--server.port",
            str(port),
            "--server.headless",
            "true",
            "--server.fileWatcherType",
            "none",
            "--browser.gatherUsageStats",
            "false",
        ]
        log_path = tmp_path / f"streamlit-{port}.log"
        log_file = log_path.open("w", encoding="utf-8")
        logs.append((log_path, log_file))
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log_file, stderr=log_file)
        processes.append(process)
        url = f"http://127.0.0.1:{port}"
        wait_until_up(f"{url}/_stcore/health")
        return url

    yield start
    for process in processes:
        process.terminate()
        process.wait(timeout=15)
    for log_path, log_file in logs:
        log_file.close()
        # Pytest shows captured output on failure, preserving otherwise hidden UI errors.
        print(log_path.read_text(encoding="utf-8", errors="replace"))


def open_page(page: Page, url: str):
    page.goto(url)
    # A marker that a page reload would remove: refreshes must happen within the page.
    page.evaluate("window.__notReloaded = true")
    return page.get_by_test_id("stSidebar")


def upload(sidebar, name: str, content: bytes) -> None:
    files = {"name": name, "mimeType": "application/pdf", "buffer": content}
    sidebar.locator("input[type=file]").set_input_files(files)
    sidebar.get_by_role("button", name="Import").click()


def test_upload_shows_progress_and_selects_the_finished_document(page, backend, start_ui):
    fake, api_url = backend
    fake.extractor.release.clear()  # the import stays in "Importing" until released
    sidebar = open_page(page, start_ui(api_url))
    expect(sidebar).to_contain_text("No documents yet", timeout=TIMEOUT_MS)

    upload(sidebar, "manual.pdf", PDF)

    expect(sidebar).to_contain_text("manual.pdf: import started.", timeout=TIMEOUT_MS)
    # Elapsed time of the running import; a timezone mix-up would show hours instead.
    expect(sidebar).to_contain_text(
        re.compile(r"Importing · manual\.pdf · \d{1,2} s"), timeout=TIMEOUT_MS
    )
    expect(sidebar).to_contain_text("refreshes automatically")
    expect(sidebar).to_contain_text("No document is ready to search yet.")
    expect(sidebar.get_by_test_id("stCheckbox")).to_have_count(0)

    fake.extractor.release.set()

    expect(sidebar).to_contain_text("Ready · manual.pdf", timeout=TIMEOUT_MS)
    selection = sidebar.get_by_test_id("stCheckbox")
    expect(selection).to_contain_text("manual.pdf", timeout=TIMEOUT_MS)
    expect(sidebar.get_by_role("checkbox")).to_be_checked()
    expect(sidebar).not_to_contain_text("refreshes automatically", timeout=TIMEOUT_MS)
    assert page.evaluate("window.__notReloaded === true")


def test_rejected_file_shows_the_api_message(page, backend, start_ui):
    _, api_url = backend
    sidebar = open_page(page, start_ui(api_url))

    upload(sidebar, "fake.pdf", b"plain text, not a PDF")

    expect(sidebar).to_contain_text("fake.pdf: The file is not a PDF", timeout=TIMEOUT_MS)
    expect(sidebar).to_contain_text("No documents yet")


def test_failed_import_shows_its_error(page, backend, start_ui):
    fake, api_url = backend
    fake.extractor.fail = True
    sidebar = open_page(page, start_ui(api_url))

    upload(sidebar, "broken.pdf", PDF)

    expect(sidebar).to_contain_text("Failed · broken.pdf", timeout=TIMEOUT_MS)
    expect(sidebar).to_contain_text("RuntimeError: extraction crashed")
    expect(sidebar).to_contain_text("import the same file again")
    expect(sidebar).to_contain_text("No document is ready to search yet.")
    expect(sidebar.get_by_test_id("stCheckbox")).to_have_count(0)


def test_unreachable_backend_shows_how_to_start_it(page, start_ui):
    sidebar = open_page(page, start_ui(f"http://127.0.0.1:{free_port()}"))

    expect(sidebar).to_contain_text("The backend API is not reachable", timeout=TIMEOUT_MS)
    expect(sidebar).to_contain_text("uv run uvicorn docugraph.api.app:app")


def test_page_shows_the_documents_once_a_late_backend_has_started(page, tmp_path, start_ui):
    # As with the VS Code compound configuration: the UI is up before the backend.
    port = free_port()
    sidebar = open_page(page, start_ui(f"http://127.0.0.1:{port}"))
    expect(sidebar).to_contain_text("may still be starting", timeout=TIMEOUT_MS)
    expect(sidebar).to_contain_text("Trying again every 2 s")

    with serve(FakeBackend(tmp_path), port):
        expect(sidebar).to_contain_text("No documents yet", timeout=TIMEOUT_MS)
        expect(sidebar).not_to_contain_text("not reachable")
        expect(sidebar).not_to_contain_text("Trying again")
    assert page.evaluate("window.__notReloaded === true")


def test_long_document_names_are_selectable_independently(page, backend, start_ui):
    _, api_url = backend
    sidebar = open_page(page, start_ui(api_url))
    names = [
        "BN81-22481A-01_WEB_G55T_EU_L25_221130_ENG.pdf",
        "BN81-22481A-01_WEB_G55T_EU_L25_221130_DEU.pdf",
    ]
    for index, name in enumerate(names):
        upload(sidebar, name, PDF + str(index).encode())
        expect(
            sidebar.get_by_test_id("stCheckbox").filter(has_text=name).get_by_role("checkbox")
        ).to_be_checked(timeout=TIMEOUT_MS)
    english = sidebar.get_by_test_id("stCheckbox").filter(has_text=names[0]).get_by_role("checkbox")
    german = sidebar.get_by_test_id("stCheckbox").filter(has_text=names[1]).get_by_role("checkbox")
    sidebar.get_by_test_id("stCheckbox").filter(has_text=names[0]).locator("label").click()
    expect(english).not_to_be_checked()
    expect(german).to_be_checked()
    for name in names:
        label = sidebar.get_by_test_id("stCheckbox").filter(has_text=name)
        expect(label).to_contain_text(name)
        assert label.evaluate("el => el.scrollWidth <= el.clientWidth")


def test_upload_notice_does_not_render_filename_as_a_link(page, backend, start_ui):
    _, api_url = backend
    sidebar = open_page(page, start_ui(api_url))
    name = "[manual](example.com).pdf"
    upload(sidebar, name, b"invalid PDF")
    notice = sidebar.get_by_test_id("stAlert").filter(has_text="The file is not a PDF")
    expect(notice).to_contain_text(name, timeout=TIMEOUT_MS)
    expect(notice.get_by_role("link")).to_have_count(0)


def test_question_shows_the_answer_and_its_source_passage(page, backend, start_ui):
    _, api_url = backend
    sidebar = open_page(page, start_ui(api_url))
    upload(sidebar, "manual.pdf", PDF)
    expect(sidebar.get_by_role("checkbox")).to_be_checked(timeout=TIMEOUT_MS)
    main = page.get_by_test_id("stMain")

    main.get_by_label("Question").fill("Which cable do I connect?")
    main.get_by_role("button", name="Ask").click()

    expect(main).to_contain_text("The cable is blue.", timeout=TIMEOUT_MS)
    expect(main).to_contain_text("Answered from the cited passages")
    source = main.get_by_test_id("stExpander")
    expect(source).to_have_count(1)
    expect(source).to_contain_text("[S1] · manual.pdf · PDF page 16 · Connecting the Power")
    passage = source.get_by_text("Connect the blue power cable.")
    expect(passage).to_be_hidden()
    source.get_by_text("PDF page 16").click()
    expect(passage).to_be_visible()


def test_demo_script_runs_its_checks_against_the_real_page(browser, backend, start_ui, tmp_path):
    # The scripted demo of examples/demo.py, with the fake manual instead of the demo manual.
    # It shares the module's browser: Playwright allows one sync session per thread.
    from test_demo import load_demo

    demo = load_demo()
    fake, api_url = backend
    ui_url = start_ui(api_url)
    pdf = tmp_path / "manual.pdf"
    pdf.write_bytes(PDF)
    lines = []

    cases = [
        demo.DemoCase("Which cable do I connect?", 16, (r"blue",)),
        demo.DemoCase("Which cable is red?", 3, (r"red",)),
    ]
    assert not demo.run_demo(ui_url, pdf, cases, timeout_s=20, report=lines.append, browser=browser)
    assert lines == [
        "Import manual.pdf: imported",
        "PASS  Which cable do I connect?",
        "FAIL  Which cable is red?",
        "      answer lacks 'red'",
        "      no source on PDF page 3 of manual.pdf (cited: 16)",
    ]

    lines.clear()
    fake.ollama.response["message"]["content"] = reply("insufficient_evidence", "", ())
    gap = [demo.DemoCase("What does it cost?", None)]
    assert demo.run_demo(ui_url, pdf, gap, timeout_s=20, report=lines.append, browser=browser)
    assert lines == ["Import manual.pdf: already imported", "PASS  What does it cost?"]
