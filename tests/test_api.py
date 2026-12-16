import io
import threading
import time

import httpx
import pytest
from helpers import FakeBackend, FakeOllama, reply
from qdrant_client.http.exceptions import ResponseHandlingException

from docugraph.answering import NON_ANSWERS, KnowledgeGap
from docugraph.api.imports import safe_filename
from docugraph.config import Settings
from docugraph.ingestion.pipeline import INTERRUPTED_MESSAGE
from docugraph.ingestion.storage import FileStore

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect:UserWarning")

PDF = b"%PDF-1.7 power manual"


@pytest.fixture
def setup(tmp_path):
    setup = FakeBackend(tmp_path)
    yield setup
    setup.close()


def upload(client, content=PDF, name="manual.pdf"):
    return client.post("/documents", files={"file": (name, content, "application/pdf")})


def leftover_uploads(settings) -> list:
    return list(settings.uploads_dir.glob("**/*.pdf"))


def wait_for_status(client, document_id, expected, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        document = client.get(f"/documents/{document_id}").json()
        if document["status"] == expected:
            return document
        time.sleep(0.02)
    raise AssertionError(f"{document_id} did not reach {expected}: {document}")


def test_upload_is_imported_in_the_background_and_listed(setup):
    with setup.client() as client:
        response = upload(client, name="Samsung manual.pdf")
        assert response.status_code == 202
        body = response.json()
        assert body["duplicate"] is False
        assert body["document"]["filename"] == "Samsung manual.pdf"
        assert body["document"]["status"] in {"pending", "processing", "completed"}

        document = wait_for_status(client, body["document"]["id"], "completed")

        assert document["error_message"] is None
        assert [d["id"] for d in client.get("/documents").json()] == [document["id"]]
        assert client.get("/documents", params={"status": "failed"}).json() == []
    # The temporary upload is removed; the original is kept in the document store.
    assert leftover_uploads(setup.settings) == []
    assert FileStore(setup.settings.documents_dir).original_path(document["id"]).is_file()


def test_same_content_is_not_imported_twice(setup):
    with setup.client() as client:
        first = upload(client).json()["document"]
        wait_for_status(client, first["id"], "completed")

        again = upload(client, name="copy.pdf")

        assert again.status_code == 200
        assert again.json()["duplicate"] is True
        assert again.json()["document"]["id"] == first["id"]
        assert len(client.get("/documents").json()) == 1


def test_failed_import_reports_its_error_and_is_retried_on_a_new_upload(setup):
    setup.extractor.fail = True
    with setup.client() as client:
        document_id = upload(client).json()["document"]["id"]
        failed = wait_for_status(client, document_id, "failed")
        assert "extraction crashed" in failed["error_message"]

        setup.extractor.fail = False
        retry = upload(client)

        assert retry.status_code == 202
        assert retry.json()["document"]["id"] == document_id
        wait_for_status(client, document_id, "completed")


def test_failed_import_queued_for_retry_is_not_queued_twice(setup):
    setup.extractor.fail = True
    with setup.client() as client:
        failed_id = upload(client).json()["document"]["id"]
        wait_for_status(client, failed_id, "failed")
        setup.extractor.fail = False
        setup.extractor.release.clear()  # the next import blocks the single worker
        upload(client, b"%PDF-1.7 other manual", "other.pdf")

        first_retry = upload(client)
        second_retry = upload(client)

        assert (first_retry.status_code, second_retry.status_code) == (202, 200)
        assert second_retry.json()["duplicate"] is True
        setup.extractor.release.set()
        wait_for_status(client, failed_id, "completed")


@pytest.mark.parametrize(
    ("content", "message"),
    [(b"plain text", "not a PDF"), (b"", "not a PDF"), (PDF + b"x" * 2000, "limit of 0 MB")],
    ids=["text", "empty", "too-large"],
)
def test_invalid_uploads_are_rejected_without_registering(tmp_path, content, message):
    setup = FakeBackend(tmp_path, max_upload_bytes=1000)
    try:
        with setup.client() as client:
            response = upload(client, content)

            assert response.status_code == 422
            assert response.json()["code"] == "invalid_upload"
            assert message in response.json()["message"]
            assert client.get("/documents").json() == []
        assert leftover_uploads(setup.settings) == []
    finally:
        setup.close()


def test_unknown_document_is_404(setup):
    with setup.client() as client:
        response = client.get("/documents/not-a-document")

    assert response.status_code == 404
    assert response.json() == {
        "code": "document_not_found",
        "message": "Document not found: not-a-document",
        "service": None,
        "errors": [],
    }


def test_import_interrupted_by_a_crash_is_marked_failed_at_startup(setup, tmp_path):
    pdf = tmp_path / "left.pdf"
    pdf.write_bytes(PDF)
    pending = setup.documents.register(pdf)

    with setup.client() as client:
        document = client.get(f"/documents/{pending.id}").json()

    assert document["status"] == "failed"
    assert document["error_message"] == INTERRUPTED_MESSAGE


def test_startup_removes_abandoned_uploads_without_touching_stored_documents(setup):
    abandoned = setup.settings.uploads_dir / ("a" * 32)
    abandoned.mkdir(parents=True)
    (abandoned / "manual.pdf").write_bytes(PDF)
    (abandoned / "partial.tmp").write_bytes(b"partial upload")
    unrelated = setup.settings.uploads_dir / "keep"
    unrelated.mkdir()
    (unrelated / "notes.txt").write_text("keep", encoding="utf-8")
    original = setup.settings.documents_dir / ("b" * 32) / "original.pdf"
    original.parent.mkdir(parents=True)
    original.write_bytes(PDF)

    with setup.client():
        assert not abandoned.exists()
        assert (unrelated / "notes.txt").read_text(encoding="utf-8") == "keep"
        assert original.read_bytes() == PDF


def test_shutdown_cleans_cancelled_uploads_and_finishes_the_running_import(setup):
    factory = setup.services(setup.settings)
    services = next(factory)
    queue = services.imports
    running = threading.Event()
    release = threading.Event()
    cancelled_cleanup = threading.Event()
    real_run = queue._importer.run
    real_finish = queue._finish

    def blocked_run(record, path):
        running.set()
        assert release.wait(10)
        return real_run(record, path)

    def finish(document_id, path):
        real_finish(document_id, path)
        if path.name == "queued.pdf":
            cancelled_cleanup.set()

    queue._importer.run = blocked_run
    queue._finish = finish
    stopping = None
    try:
        first = queue.submit(io.BytesIO(PDF), "running.pdf")
        assert running.wait(10)
        second = queue.submit(io.BytesIO(PDF + b" other"), "queued.pdf")
        stopping = threading.Thread(target=queue.shutdown)
        stopping.start()
        assert cancelled_cleanup.wait(10)
        assert [p.name for p in leftover_uploads(setup.settings)] == ["running.pdf"]
        assert setup.documents.get(second.document.id).status == "pending"
        release.set()
        stopping.join(timeout=10)
        assert not stopping.is_alive()
        assert leftover_uploads(setup.settings) == []
        assert queue._queued == set()
        assert setup.documents.get(first.document.id).status == "completed"
        assert FileStore(setup.settings.documents_dir).original_path(first.document.id).is_file()
        queue._importer.recover_interrupted()
        assert setup.documents.get(second.document.id).status == "failed"
    finally:
        release.set()
        if stopping is not None:
            stopping.join(timeout=10)
        factory.close()


def test_rejected_queue_submission_removes_the_upload(setup):
    factory = setup.services(setup.settings)
    queue = next(factory).imports
    try:
        queue.shutdown()
        with pytest.raises(RuntimeError, match="shutdown"):
            queue.submit(io.BytesIO(PDF), "manual.pdf")
        assert leftover_uploads(setup.settings) == []
        assert queue._queued == set()
    finally:
        factory.close()


def test_question_returns_the_answer_with_document_name_and_pdf_pages(setup):
    setup.ollama.response["message"]["content"] = reply(answer="Use the blue cable.")
    with setup.client() as client:
        document_id = upload(client, name="manual.pdf").json()["document"]["id"]
        wait_for_status(client, document_id, "completed")

        response = client.post(
            "/questions", json={"question": " Which cable? ", "document_ids": [document_id]}
        )

    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "Which cable?"
    assert (body["status"], body["gap"], body["text"]) == ("answered", None, "Use the blue cable.")
    assert body["model"] == "test-model"
    assert body["searched_document_ids"] == [document_id]
    [citation] = body["citations"]
    assert citation["label"] == "S1"
    assert citation["document_id"] == document_id
    assert citation["filename"] == "manual.pdf"
    assert citation["pdf_pages"] == [16]
    assert citation["headings"] == ["Connecting the Power"]
    assert "blue power cable" in citation["text"]
    [search_pass] = body["passes"]
    assert search_pass["query"] == "Which cable?" and search_pass["rewrite_seconds"] is None
    assert search_pass["cited_chunk_ids"] == [citation["chunk_id"]]
    assert search_pass["status"] == "answered" and search_pass["generation_seconds"] is not None
    assert body["decisions"] == []
    assert body["generation_seconds"] == search_pass["generation_seconds"]


@pytest.mark.parametrize(("limit", "sources"), [(1, 1), (5, 2)])
def test_question_gives_the_model_the_configured_number_of_hits(setup, limit, sources):
    setup.settings = setup.settings.model_copy(update={"retrieval_limit": limit})
    with setup.client() as client:
        ids = [
            upload(client, content=PDF + suffix, name=f"{name}.pdf").json()["document"]["id"]
            for name, suffix in [("first", b""), ("second", b"% second")]
        ]
        for document_id in ids:
            wait_for_status(client, document_id, "completed")

        response = client.post("/questions", json={"question": "Which cable?"})

    assert response.status_code == 200
    prompt = setup.ollama.requests[-1]["messages"][-1]["content"]
    assert prompt.count("<source id=") == sources


def test_question_about_documents_that_are_not_imported_is_a_non_answer(setup):
    with setup.client() as client:
        response = client.post(
            "/questions", json={"question": "Which cable?", "document_ids": ["x"]}
        )

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "insufficient_evidence"
    assert body["gap"] == KnowledgeGap.NO_SEARCHABLE_DOCUMENTS
    assert body["text"] == NON_ANSWERS[KnowledgeGap.NO_SEARCHABLE_DOCUMENTS]
    assert body["not_searchable"] == ["x"]
    assert body["citations"] == [] and body["model"] is None
    assert setup.ollama.requests == []


@pytest.mark.parametrize(
    "body",
    [
        {"question": "   "},
        {"question": "x" * 1001},
        {"question": "Which cable?", "limit": 50},
        {"document_ids": ["x"]},
    ],
)
def test_invalid_questions_are_rejected(setup, body):
    with setup.client() as client:
        response = client.post("/questions", json=body)

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_input"
    assert setup.ollama.requests == []


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("manual.pdf", "manual.pdf"),
        ("Manual.PDF", "Manual.pdf"),
        ("..\\..\\secret.pdf", "secret.pdf"),
        ("C:\\Users\\me\\manual.pdf", "manual.pdf"),  # full path from a Windows client
        ("../etc/passwd", "passwd.pdf"),
        ("a<b>:c?.pdf", "a_b__c_.pdf"),
        ("", "document.pdf"),
        (None, "document.pdf"),
        ("...", "document.pdf"),
    ],
)
def test_upload_names_are_made_safe(filename, expected):
    assert safe_filename(filename) == expected


def test_settings_place_uploads_inside_the_data_directory(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path)

    assert settings.uploads_dir == tmp_path / "uploads"
    assert settings.max_upload_mb == 200


def imported(client) -> str:
    document_id = upload(client).json()["document"]["id"]
    wait_for_status(client, document_id, "completed")
    return document_id


@pytest.mark.parametrize(
    ("failure", "status_code", "code", "message"),
    [
        ({"error": httpx.ConnectError("refused")}, 503, "service_unavailable", "not reachable"),
        ({"error": httpx.ReadTimeout("slow")}, 504, "service_timeout", "did not answer in time"),
        (
            {"status": 404, "response": {"error": "model 'test-model' not found"}},
            502,
            "service_error",
            "HTTP 404: model 'test-model' not found",
        ),
        (
            {
                "response": {
                    **FakeOllama().response,
                    "message": {"role": "assistant", "content": "Blue."},
                }
            },
            502,
            "invalid_model_reply",
            "not a valid answer",
        ),
    ],
    ids=["unreachable", "timeout", "model-missing", "invalid-reply"],
)
def test_ollama_failures_are_reported_as_service_errors(setup, failure, status_code, code, message):
    with setup.client() as client:
        document_id = imported(client)
        for name, value in failure.items():
            setattr(setup.ollama, name, value)

        response = client.post("/questions", json={"question": "Which cable?"})

    body = response.json()
    assert response.status_code == status_code
    assert (body["code"], body["service"]) == (code, "Ollama")
    assert message in body["message"]
    # The failure is not reported as a knowledge gap, and the document stays usable.
    assert "status" not in body
    assert setup.documents.get(document_id).status == "completed"


def test_qdrant_failure_during_a_question_is_a_service_error(setup, monkeypatch):
    with setup.client() as client:
        imported(client)

        def fail(*args, **kwargs):
            raise ResponseHandlingException(httpx.ConnectError("refused"))

        monkeypatch.setattr(setup.qdrant, "collection_exists", fail)
        response = client.post("/questions", json={"question": "Which cable?"})

    assert response.status_code == 503
    assert (response.json()["code"], response.json()["service"]) == (
        "service_unavailable",
        "Qdrant",
    )
    assert "docker compose up -d" in response.json()["message"]
    assert setup.ollama.requests == []


def test_qdrant_failure_during_an_import_is_stored_readably(setup, monkeypatch):
    def fail(*args, **kwargs):
        raise ResponseHandlingException(httpx.ConnectError("refused"))

    monkeypatch.setattr(setup.qdrant, "collection_exists", fail)
    with setup.client() as client:
        document_id = upload(client).json()["document"]["id"]
        failed = wait_for_status(client, document_id, "failed")

    assert failed["error_message"].startswith("ServiceUnavailableError: Qdrant is not reachable")


def test_missing_search_index_for_completed_documents_is_reported(setup):
    with setup.client() as client:
        imported(client)
        setup.qdrant.delete_collection("chunks")

        response = client.post("/questions", json={"question": "Which cable?"})

    assert response.status_code == 500
    assert response.json()["code"] == "search_index_error"
    assert "Collection chunks not found" in response.json()["message"]


def test_invalid_input_names_each_field(setup):
    with setup.client() as client:
        question = client.post("/questions", json={"question": " ", "extra": 1})
        no_file = client.post("/documents")

    body = question.json()
    assert (question.status_code, body["code"]) == (422, "invalid_input")
    assert {e["field"] for e in body["errors"]} == {"question", "extra"}
    assert body["message"].startswith("Invalid input: ")
    assert no_file.json()["errors"][0]["field"] == "file"


def test_unknown_route_uses_the_same_error_format(setup):
    with setup.client() as client:
        response = client.get("/nothing-here")

    assert response.status_code == 404
    assert response.json()["code"] == "http_error"


def test_unexpected_errors_are_logged_but_not_exposed(setup, monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise RuntimeError("secret internal detail")

    with setup.client(raise_server_exceptions=False) as client:
        monkeypatch.setattr(setup.documents, "list_documents", fail)  # after startup recovery
        response = client.get("/documents")

    assert response.status_code == 500
    assert response.json()["code"] == "internal_error"
    assert "secret" not in response.text
    assert "secret internal detail" in caplog.text
