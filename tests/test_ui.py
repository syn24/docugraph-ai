import ast
import json
import os
import socket
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from docugraph.ui.answers import (
    GAP_HINTS,
    markdown_text,
    pdf_pages_label,
    source_documents,
    source_title,
    status_notice,
)
from docugraph.ui.client import QUESTION_TIMEOUT_SECONDS, ApiClient, ApiError
from docugraph.ui.documents import (
    RETRY_HINT,
    DocumentEntry,
    Notice,
    document_entries,
    document_labels,
    escape_markdown,
    format_duration,
    has_active_imports,
    next_selection,
    upload_files,
)

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = ROOT / "src" / "docugraph" / "ui"
APP = UI_DIR / "app.py"
# Backend libraries the UI must not load: it reaches all business logic over HTTP.
BACKEND_LIBRARIES = {
    "docling",
    "fastapi",
    "qdrant_client",
    "sentence_transformers",
    "sqlalchemy",
    "torch",
    "transformers",
}


NOW = datetime(2026, 10, 5, 12, 0, tzinfo=UTC)


def document(id_, filename="manual.pdf", status="completed", error=None, updated_at=NOW):
    return {
        "id": id_,
        "filename": filename,
        "status": status,
        "error_message": error,
        "updated_at": updated_at.isoformat().replace("+00:00", "Z"),
    }


def citation(
    label="S1", filename="manual.pdf", pages=(34,), headings=("Setup", "Stand"), document_id="a"
):
    return {
        "label": label,
        "document_id": document_id,
        "filename": filename,
        "chunk_id": f"chunk-{label}",
        "pdf_pages": list(pages),
        "headings": list(headings),
        "text": f"Passage {label}: the height is 697.3 mm.",
    }


def answer(status="answered", gap=None, text="The height is 697.3 mm [S1].", **fields):
    body = {
        "question": "How tall is the stand?",
        "status": status,
        "gap": gap,
        "text": text,
        "citations": [citation()] if status != "insufficient_evidence" else [],
        "unknown_citations": [],
        "searched_document_ids": ["a"],
        "not_searchable": [],
        "model": "qwen3.5:4b",
        "retrieval_seconds": 0.4,
        "generation_seconds": 12.3 if gap != "no_searchable_documents" else None,
    }
    return {**body, **fields}


def api(handler) -> ApiClient:
    return ApiClient(
        httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(handler))
    )


# --- HTTP client -----------------------------------------------------------------------


def test_upload_sends_the_pdf_as_multipart_and_returns_the_body():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"], seen["body"] = request.url.path, request.content
        return httpx.Response(202, json={"document": document("a"), "duplicate": False})

    result = api(handler).upload("manual.pdf", b"%PDF-1.7")

    assert seen["path"] == "/documents"
    assert b'filename="manual.pdf"' in seen["body"] and b"%PDF-1.7" in seen["body"]
    assert result["document"]["id"] == "a"


def test_api_error_body_becomes_an_api_error_with_its_message():
    def handler(request):
        body = {"code": "invalid_upload", "message": "The file is not a PDF"}
        return httpx.Response(422, json=body)

    with pytest.raises(ApiError, match="The file is not a PDF") as raised:
        api(handler).upload("x.pdf", b"x")
    assert (raised.value.code, raised.value.status_code) == ("invalid_upload", 422)


def test_error_without_the_api_format_names_the_http_status():
    with pytest.raises(ApiError, match="HTTP 502") as raised:
        api(lambda request: httpx.Response(502, text="Bad gateway")).list_documents()
    assert raised.value.code == "error"


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        (
            httpx.ConnectError("refused"),
            "api_unreachable",
            r"not reachable at http://api.test.*may still be starting",
        ),
        (httpx.ReadTimeout("slow"), "api_timeout", "did not answer in time"),
        (httpx.ConnectTimeout("slow"), "api_unreachable", "may still be starting"),
    ],
)
def test_unreachable_or_slow_backend_is_an_api_error(error, code, message):
    def handler(request):
        raise error

    with pytest.raises(ApiError, match=message) as raised:
        api(handler).list_documents()
    assert raised.value.code == code
    assert raised.value.backend_unavailable


def test_error_answered_by_the_backend_does_not_count_as_unavailable():
    with pytest.raises(ApiError) as raised:
        api(lambda request: httpx.Response(502, text="Bad gateway")).list_documents()
    assert not raised.value.backend_unavailable


def test_document_list_timeout_finishes_before_the_panel_refresh():
    seen = {}

    def handler(request):
        seen.update(request.extensions["timeout"])
        return httpx.Response(200, json=[])

    assert api(handler).list_documents() == []
    assert all(0 < seconds < 2 for seconds in seen.values())


def test_ask_posts_the_question_with_the_selection_and_waits_for_the_model():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"], seen["body"] = request.url.path, json.loads(request.content)
        seen["timeout"] = request.extensions["timeout"]["read"]
        return httpx.Response(200, json=answer())

    result = api(handler).ask("How tall is the stand?", ["a", "b"])

    assert seen["path"] == "/questions"
    assert seen["body"] == {"question": "How tall is the stand?", "document_ids": ["a", "b"]}
    assert seen["timeout"] == QUESTION_TIMEOUT_SECONDS
    assert result["status"] == "answered"


# --- answer logic ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pages", "label"),
    [
        ([34], "PDF page 34"),
        ([35, 34, 34], "PDF pages 34–35"),
        ([3, 5], "PDF pages 3, 5"),
        ([], "PDF page unknown"),
    ],
)
def test_pdf_page_positions_are_labelled_as_such(pages, label):
    assert pdf_pages_label(pages) == label


def test_source_title_names_label_document_pdf_page_and_heading_literally():
    title = source_title(citation(pages=(16, 17), headings=("Power",)), "a_b_.pdf")

    assert title == r"\[S1\] · a\_b\_\.pdf · PDF pages 16–17 · Power"
    plain = source_title(citation(headings=()), "manual.pdf")
    assert plain == r"\[S1\] · manual\.pdf · PDF page 34"


def test_sources_name_documents_as_the_document_list_does():
    citations = [
        citation("S1", document_id="11111111-a"),
        citation("S2", document_id="22222222-b"),
        citation("S3", document_id="11111111-a"),
    ]
    listed = document_labels([document("11111111-a"), document("22222222-b")])

    assert source_documents(citations, listed) == listed
    # Without the list, equal file names are still told apart among the cited documents.
    assert source_documents(citations, {}) == {
        "11111111-a": "manual.pdf (11111111)",
        "22222222-b": "manual.pdf (22222222)",
    }
    assert source_documents(citations[:1], {}) == {"11111111-a": "manual.pdf"}


def test_answer_text_is_shown_literally_with_its_line_breaks():
    assert markdown_text("![x](http://e.test/a)\n1. step") == (
        r"\!\[x\]\(http\://e\.test/a\)" + "  \n" + r"1\. step"
    )


def test_answered_status_reminds_that_a_citation_is_not_proof():
    notice = status_notice(answer())

    assert notice.level == "success"
    assert "not that it is correct" in notice.text


@pytest.mark.parametrize(
    ("unknown", "reason"),
    [(["S9"], "cites sources that were not retrieved (S9)"), ([], "cites no source")],
)
def test_unverified_answer_is_a_warning_with_its_reason(unknown, reason):
    notice = status_notice(answer("unverified", unknown_citations=unknown))

    assert notice.level == "warning"
    assert reason in notice.text


@pytest.mark.parametrize("gap", sorted(GAP_HINTS))
def test_knowledge_gap_shows_the_api_text_and_a_hint(gap):
    notice = status_notice(answer("insufficient_evidence", gap, "No answer: ..."))

    assert notice == Notice("info", f"No answer: ... {GAP_HINTS[gap]}")


# --- document logic --------------------------------------------------------------------


def test_entries_show_readable_status_and_errors_and_tell_equal_names_apart():
    documents = [
        document("11111111-a", "manual.pdf"),
        document("22222222-b", "manual.pdf", "failed", "ServiceUnavailableError: Qdrant ..."),
        document("33333333-c", "other.pdf", "processing", updated_at=NOW - timedelta(seconds=75)),
    ]

    assert document_entries(documents, NOW) == [
        DocumentEntry(r":material/check_circle: Ready · manual\.pdf \(11111111\)", ""),
        DocumentEntry(
            r":material/error: Failed · manual\.pdf \(22222222\)",
            "ServiceUnavailableError: Qdrant ...",
        ),
        DocumentEntry(r":material/sync: Importing · other\.pdf · 1 min 15 s", ""),
    ]
    assert document_labels(documents)["33333333-c"] == "other.pdf"
    assert has_active_imports(documents)
    assert not has_active_imports([document("a"), document("b", status="failed")])


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(0, "0 s"), (59.9, "59 s"), (60, "1 min 00 s"), (605, "10 min 05 s"), (-3, "0 s")],
)
def test_durations_are_short_and_never_negative(seconds, text):
    assert format_duration(seconds) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a_b_.pdf", r"a\_b\_\.pdf"),
        ("[link](x).pdf", r"\[link\]\(x\)\.pdf"),
        ("# *bold* `code`", r"\# \*bold\* \`code\`"),
        (r"back\slash :material/x:", r"back\\slash \:material/x\:"),
    ],
)
def test_markdown_in_file_names_is_shown_literally(text, expected):
    assert escape_markdown(text) == expected


def test_selection_starts_with_all_completed_documents():
    assert next_selection(None, None, ["a", "b"]) == ["a", "b"]


def test_selection_keeps_the_users_choice_and_adds_newly_completed_documents():
    # The user deselected b; c completed since the last refresh; a was removed.
    assert next_selection(["a"], ["a", "b"], ["b", "c"]) == ["c"]
    assert next_selection(["a"], ["a", "b"], ["a", "b"]) == ["a"]
    assert next_selection([], ["a"], ["a"]) == []


class FakeApi:
    """Stand-in for ApiClient: returns prepared documents and records uploads."""

    def __init__(self, documents=(), error=None, upload_results=None, answer=None):
        self.documents = list(documents)
        self.error = error
        self.upload_results = upload_results or {}
        self.uploads = []
        # The answer to every question, or an ApiError to raise.
        self.answer = answer
        self.questions = []

    def list_documents(self):
        if self.error:
            raise self.error
        return self.documents

    def upload(self, filename, content):
        self.uploads.append((filename, content))
        result = self.upload_results[filename]
        if isinstance(result, Exception):
            raise result
        return result

    def ask(self, question, document_ids):
        self.questions.append((question, document_ids))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_upload_reports_started_known_and_failed_files_separately():
    fake = FakeApi(
        upload_results={
            "new.pdf": {"document": document("a", status="pending"), "duplicate": False},
            "known.pdf": {"document": document("b"), "duplicate": True},
            "bad.pdf": ApiError("The file is not a PDF", "invalid_upload", 422),
        }
    )

    notices = upload_files(fake, [("new.pdf", b"1"), ("known.pdf", b"2"), ("bad.pdf", b"3")])

    assert notices == [
        Notice("success", "new.pdf: import started."),
        Notice("info", "known.pdf: this content is already in the list (ready)."),
        Notice("error", "bad.pdf: The file is not a PDF"),
    ]
    assert [name for name, _ in fake.uploads] == ["new.pdf", "known.pdf", "bad.pdf"]


# --- Streamlit page --------------------------------------------------------------------


@pytest.fixture
def run_app(monkeypatch):
    def run(fake: FakeApi) -> AppTest:
        monkeypatch.setattr(ApiClient, "for_url", classmethod(lambda cls, url: fake))
        app = AppTest.from_file(str(APP), default_timeout=30)
        return app.run()

    return run


def test_page_lists_documents_and_selects_completed_ones(run_app):
    fake = FakeApi(
        [
            document("a", "manual-en.pdf"),
            document("b", "manual-de.pdf"),
            document("c", "broken.pdf", "failed", "EmptyDocumentError: No text found"),
        ]
    )

    app = run_app(fake)

    assert not app.exception
    lines = [m.value for m in app.sidebar.markdown]
    assert len(lines) == 1
    assert lines[0].endswith(r"broken\.pdf")
    assert app.sidebar.text[0].value == "EmptyDocumentError: No text found"
    assert len(app.sidebar.checkbox) == 2
    assert app.session_state["selected_document_ids"] == ["a", "b"]


def test_deselecting_all_documents_shows_a_warning(run_app):
    app = run_app(FakeApi([document("a")]))

    app.sidebar.checkbox[0].uncheck().run()

    assert app.session_state["selected_document_ids"] == []
    assert "No document selected" in app.sidebar.warning[0].value


def test_checkbox_selection_survives_refresh_and_adds_new_completed_documents(run_app):
    fake = FakeApi([document("a"), document("b", "second.pdf", "processing")])
    app = run_app(fake)
    app.sidebar.checkbox[0].uncheck().run()
    fake.documents[1]["status"] = "completed"
    app.run()
    assert not app.exception
    assert [box.value for box in app.sidebar.checkbox] == [False, True]
    assert app.session_state["selected_document_ids"] == ["b"]
    app.run()
    assert app.session_state["selected_document_ids"] == ["b"]


def test_selection_survives_a_refresh_while_the_backend_is_unreachable(run_app):
    fake = FakeApi([document("a", "en.pdf"), document("b", "de.pdf")])
    app = run_app(fake)
    app.sidebar.checkbox[0].uncheck().run()

    fake.error = ApiError("The backend API is not reachable", "api_unreachable")
    app.run()
    assert len(app.sidebar.checkbox) == 0
    fake.error = None
    app.run()

    assert not app.exception
    assert [box.value for box in app.sidebar.checkbox] == [False, True]
    assert app.session_state["selected_document_ids"] == ["b"]


def test_upload_notices_show_markdown_file_names_literally(run_app):
    app = run_app(FakeApi([]))
    name = "[manual](https://example.com).pdf"
    app.session_state["upload_notices"] = [
        Notice(level, f"{name}: notice") for level in ("success", "info", "error")
    ]
    app.run()
    for element in (app.sidebar.success[0], app.sidebar.info[0], app.sidebar.error[0]):
        assert element.value == escape_markdown(f"{name}: notice")


def test_unreachable_backend_is_shown_as_an_error(run_app):
    error = ApiError("The backend API is not reachable at http://x.", "api_unreachable")

    app = run_app(FakeApi(error=error))

    assert not app.exception
    assert app.sidebar.error[0].value == escape_markdown(f"Could not load the documents: {error}")


def test_page_keeps_trying_while_the_backend_is_starting_and_stops_once_it_answers(run_app):
    fake = FakeApi([document("a")], error=ApiError("not reachable", "api_unreachable"))

    app = run_app(fake)
    assert "Trying again every 2 s" in app.sidebar.caption[0].value
    assert app.session_state["polling"] is True

    fake.error = None
    app.run()
    assert not app.exception
    assert len(app.sidebar.error) == 0
    assert [box.value for box in app.sidebar.checkbox] == [True]
    assert app.session_state["polling"] is False


def test_error_answered_by_the_backend_is_not_retried(run_app):
    error = ApiError("Internal error.", "internal_error", 500)

    app = run_app(FakeApi(error=error))

    assert app.sidebar.error[0].value == escape_markdown(f"Could not load the documents: {error}")
    assert not any("Trying again" in caption.value for caption in app.sidebar.caption)


def test_empty_list_invites_an_import(run_app):
    app = run_app(FakeApi([]))

    assert "No documents yet" in app.sidebar.info[0].value
    assert len(app.sidebar.checkbox) == 0


def test_without_ready_documents_there_is_no_selection_but_a_note(run_app):
    app = run_app(FakeApi([document("a", "broken.pdf", "failed", "RuntimeError: crashed")]))

    assert not app.exception
    assert len(app.sidebar.checkbox) == 0
    captions = [c.value for c in app.sidebar.caption]
    assert "No document is ready to search yet." in captions
    assert RETRY_HINT in captions


def test_retry_hint_only_with_failed_imports(run_app):
    app = run_app(FakeApi([document("a")]))

    assert RETRY_HINT not in [c.value for c in app.sidebar.caption]


def test_running_import_is_shown_and_its_document_is_not_selectable_yet(run_app):
    app = run_app(FakeApi([document("a"), document("b", "new.pdf", "processing")]))

    assert not app.exception
    assert [m.value.split(" ")[1] for m in app.sidebar.markdown] == ["Importing"]
    assert len(app.sidebar.checkbox) == 1
    assert "Imports run one at a time" in app.sidebar.caption[0].value
    assert "refreshes automatically" in app.sidebar.caption[0].value


def ask(app: AppTest, question: str) -> AppTest:
    app.main.text_area[0].input(question)
    return app.main.button[0].click().run()


def test_question_searches_the_selection_and_shows_answer_and_sources(run_app):
    second = citation("S2", "manual-de.pdf", (35, 36), ("Aufbau", "Standfuß"), "b")
    fake = FakeApi(
        [document("a", "manual-en.pdf"), document("b", "manual-de.pdf")],
        answer=answer(citations=[citation(), second]),
    )
    app = run_app(fake)
    app.sidebar.checkbox[1].uncheck().run()

    app = ask(app, "How tall is the stand?")

    assert not app.exception
    assert fake.questions == [("How tall is the stand?", ["a"])]
    assert "not that it is correct" in app.main.success[0].value
    assert markdown_text("The height is 697.3 mm [S1].") in [m.value for m in app.main.markdown]
    assert [e.label for e in app.main.expander] == [
        source_title(citation(), "manual-en.pdf"),
        source_title(second, "manual-de.pdf"),
    ]
    assert app.main.expander[1].caption[0].value == "Aufbau › Standfuß"
    assert app.main.expander[1].markdown[0].value == markdown_text(second["text"])
    captions = [c.value for c in app.main.caption]
    assert any("differ from the page numbers printed" in c for c in captions)
    assert any(r"12\.3 s with qwen3\.5\:4b" in c for c in captions)

    app.run()  # e.g. after an upload: the answer stays
    assert len(app.main.expander) == 2


def test_knowledge_gap_is_shown_without_sources(run_app):
    gap = answer("insufficient_evidence", "not_in_sources", "No answer: not in the passages.")
    app = ask(run_app(FakeApi([document("a")], answer=gap)), "Who built it?")

    assert not app.exception
    assert app.main.info[0].value == escape_markdown(status_notice(gap).text)
    assert len(app.main.expander) == 0
    assert markdown_text(gap["text"]) not in [m.value for m in app.main.markdown]


def test_unverified_answer_is_shown_with_a_warning(run_app):
    unverified = answer("unverified", citations=[], unknown_citations=["S9"])
    app = ask(run_app(FakeApi([document("a")], answer=unverified)), "How tall is the stand?")

    assert "Not verified" in app.main.warning[0].value
    assert markdown_text(unverified["text"]) in [m.value for m in app.main.markdown]


def test_without_a_selection_the_question_searches_no_document(run_app):
    gap = answer("insufficient_evidence", "no_searchable_documents", "No answer: ...")
    fake = FakeApi([document("a")], answer=gap)
    app = run_app(fake)
    app.sidebar.checkbox[0].uncheck().run()

    app = ask(app, "How tall is the stand?")

    assert fake.questions == [("How tall is the stand?", [])]
    assert "Select at least one ready document" in app.main.info[0].value


def test_failed_question_shows_the_api_message_and_no_old_answer(run_app):
    fake = FakeApi([document("a")], answer=answer())
    app = ask(run_app(fake), "How tall is the stand?")
    fake.answer = ApiError("Ollama is not reachable at http://localhost:11434.", "x", 503)

    app = ask(app, "How tall is the stand?")

    assert not app.exception
    assert app.main.error[0].value == escape_markdown(
        "Could not answer the question: Ollama is not reachable at http://localhost:11434."
    )
    assert len(app.main.expander) == 0


def test_empty_question_is_not_sent(run_app):
    fake = FakeApi([document("a")], answer=answer())

    app = ask(run_app(fake), "   ")

    assert fake.questions == []
    assert "Enter a question" in app.main.warning[0].value


def test_sources_of_documents_with_equal_names_are_told_apart(run_app):
    citations = [citation("S1", document_id="11111111-a"), citation("S2", document_id="22222222-b")]
    fake = FakeApi(
        [document("11111111-a"), document("22222222-b")], answer=answer(citations=citations)
    )

    app = ask(run_app(fake), "How tall is the stand?")

    titles = [e.label for e in app.main.expander]
    assert r"manual\.pdf \(11111111\)" in titles[0]
    assert r"manual\.pdf \(22222222\)" in titles[1]


# --- UI boundary -----------------------------------------------------------------------


def imported_modules(path: Path) -> set[str]:
    modules = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            # A relative import stays inside the ui package.
            modules.add(node.module if node.level == 0 else "docugraph.ui")
    return modules


@pytest.mark.parametrize("path", sorted(UI_DIR.glob("*.py")), ids=lambda path: path.name)
def test_ui_modules_import_only_the_ui_package_and_the_settings(path):
    project = {m for m in imported_modules(path) if m.split(".")[0] == "docugraph"}
    outside = {m for m in project if not m.startswith(("docugraph.ui", "docugraph.config"))}

    assert not outside, f"{path.name} uses backend code directly: {sorted(outside)}"
    assert not {m.split(".")[0] for m in imported_modules(path)} & BACKEND_LIBRARIES


@pytest.mark.parametrize("page", [APP, UI_DIR / "evaluation.py"], ids=lambda page: page.name)
def test_running_page_loads_no_backend_code(page):
    # A fresh process, because this test process has already loaded the backend.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
    script = (
        "import runpy, sys\n"
        f"runpy.run_path({str(page)!r}, run_name='__main__')\n"
        "print('\\n'.join(sys.modules))\n"
    )
    env = {**os.environ, "DOCUGRAPH_API_URL": f"http://127.0.0.1:{closed_port}"}
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, env=env, capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    loaded = set(result.stdout.split())
    assert "docugraph.ui.client" in loaded
    backend = {
        m
        for m in loaded
        if m.split(".")[0] in BACKEND_LIBRARIES
        or (m.startswith("docugraph.") and not m.startswith(("docugraph.ui", "docugraph.config")))
    }
    assert not backend, sorted(backend)
