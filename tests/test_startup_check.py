import asyncio
import socket

import httpx
import pytest
from fastapi.testclient import TestClient
from helpers import FakeOllama, make_chat

from docugraph.api.app import build_services, create_app
from docugraph.config import Settings
from docugraph.generation.ollama import ChatResult
from docugraph.startup_check import (
    QUALITY_NOTE,
    StartupCheckError,
    gpu_share_check,
    measurement_checks,
    require_ready,
    required_checks,
    run,
    sample_answer_check,
)

MODEL = "qwen3.5:4b"
DIGEST = "d8b0f5e9760c" + "0" * 52
GIB = 1 << 30


def loaded(size=4 * GIB, size_vram=4 * GIB, model=MODEL):
    return {
        "name": model,
        "model": model,
        "size": size,
        "size_vram": size_vram,
        "context_length": 8192,
    }


class Services:
    """Answers like Qdrant and Ollama; tests switch parts off."""

    def __init__(self):
        self.qdrant = True
        self.ollama_ports = {11500}
        self.models = [MODEL]
        self.running = [loaded()]
        self.paths = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(f"{request.url.port}{request.url.path}")
        if request.url.host == "qdrant.test":
            if not self.qdrant:
                raise httpx.ConnectError("refused")
            return httpx.Response(200, text="all shards are ready")
        if request.url.port not in self.ollama_ports:
            raise httpx.ConnectError("refused")
        body = {
            "/api/version": {"version": "0.35.1"},
            "/api/tags": {"models": [{"name": name, "digest": DIGEST} for name in self.models]},
            "/api/ps": {"models": self.running},
        }[request.url.path]
        return httpx.Response(200, json=body)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))


@pytest.fixture
def settings(tmp_path):
    (tmp_path / "docling").mkdir()
    (tmp_path / "e5").mkdir()
    (tmp_path / "reranker").mkdir()
    return Settings(
        _env_file=None,
        docling_models_path=tmp_path / "docling",
        embedding_model_path=tmp_path / "e5",
        reranker_model_path=tmp_path / "reranker",
        qdrant_url="http://qdrant.test:6333",
        ollama_url="http://ollama.test:11500",
        ollama_model=MODEL,
        ollama_model_digest=DIGEST,
    )


def by_name(checks):
    return {check.name: check for check in checks}


def result(elapsed=2.0, load=1.5) -> ChatResult:
    return ChatResult(
        text="OK",
        done_reason="stop",
        prompt_tokens=10,
        output_tokens=1,
        load_seconds=load,
        elapsed_seconds=elapsed,
    )


# --- required checks -------------------------------------------------------------------


def test_ready_machine_passes_every_required_check(settings):
    checks = required_checks(settings, Services().client())

    assert [c.name for c in checks] == [
        "Docling models",
        "Embedding model",
        "Reranker model",
        "Qdrant",
        "Ollama",
        "Answer model",
    ]
    assert {c.status for c in checks} == {"ok"}
    assert "version 0.35.1" in by_name(checks)["Ollama"].detail
    require_ready(settings, Services().client())


def test_missing_model_folders_point_to_the_download_steps(settings, tmp_path):
    settings = settings.model_copy(update={"embedding_model_path": tmp_path / "missing"})

    check = by_name(required_checks(settings, Services().client()))["Embedding model"]

    assert check.status == "error"
    assert "folder not found" in check.detail and "docs/setup.md" in check.hint


def test_unreachable_qdrant_names_docker_compose(settings):
    services = Services()
    services.qdrant = False

    check = by_name(required_checks(settings, services.client()))["Qdrant"]

    assert check.status == "error"
    assert "docker compose up -d" in check.hint
    # Right after `docker compose up -d`, Qdrant refuses connections while it loads.
    assert "may still be loading" in check.hint


def test_ollama_on_the_default_port_instead_of_the_configured_one_is_named(settings):
    services = Services()
    services.ollama_ports = {11434}

    checks = by_name(required_checks(settings, services.client()))

    assert checks["Ollama"].status == "error"
    assert "not reachable at http://ollama.test:11500" in checks["Ollama"].detail
    assert "answers at http://ollama.test:11434 instead" in checks["Ollama"].hint
    assert "OLLAMA_HOST" in checks["Ollama"].hint and "Expose" in checks["Ollama"].hint
    assert "Answer model" not in checks


def test_ollama_not_running_at_all_asks_to_start_it(settings):
    services = Services()
    services.ollama_ports = set()

    check = by_name(required_checks(settings, services.client()))["Ollama"]

    assert check.status == "error"
    assert check.hint.startswith("Start Ollama")


def test_configured_default_port_is_not_probed_twice(settings):
    services = Services()
    services.ollama_ports = set()
    settings = settings.model_copy(update={"ollama_url": "http://ollama.test:11434"})

    required_checks(settings, services.client())

    assert services.paths.count("11434/api/version") == 1


@pytest.mark.parametrize(("pulled", "status"), [(["other:1b"], "error"), ([f"{MODEL}"], "ok")])
def test_answer_model_must_be_pulled(settings, pulled, status):
    services = Services()
    services.models = pulled

    check = by_name(required_checks(settings, services.client()))["Answer model"]

    assert check.status == status
    if status == "error":
        assert f"ollama pull {MODEL}" in check.hint


def test_documented_build_is_named(settings):
    check = by_name(required_checks(settings, Services().client()))["Answer model"]

    assert check.status == "ok" and "build d8b0f5e9760c" in check.detail


def test_different_build_of_the_tag_is_a_warning_that_still_starts(settings):
    # `ollama pull` replaced the documented build with a newer one under the same tag.
    settings = settings.model_copy(update={"ollama_model_digest": "a" * 64})

    check = by_name(required_checks(settings, Services().client()))["Answer model"]

    assert check.status == "warning"
    assert "build d8b0f5e9760c, not the documented build aaaaaaaaaaaa" in check.detail
    assert "DOCUGRAPH_OLLAMA_MODEL_DIGEST" in check.hint and "docs/models.md" in check.hint
    require_ready(settings, Services().client())  # a warning does not block the backend


def test_backend_logs_the_model_build_warning_with_its_hint(settings, caplog):
    settings = settings.model_copy(update={"ollama_model_digest": "a" * 64})

    require_ready(settings, Services().client())

    warnings = [record for record in caplog.records if record.name == "docugraph.startup_check"]
    assert len(warnings) == 1
    assert warnings[0].levelname == "WARNING"
    message = warnings[0].getMessage()
    assert "Answer model" in message
    assert "build d8b0f5e9760c, not the documented build aaaaaaaaaaaa" in message
    assert "DOCUGRAPH_OLLAMA_MODEL_DIGEST" in message
    assert "evaluate it again" in message


@pytest.mark.parametrize("expected", ["d8b0f5e9760c", f"sha256:{DIGEST.upper()}", ""])
def test_short_prefixed_or_empty_digest_setting_is_accepted(settings, expected):
    # The 12-character ID from `ollama list`, a "sha256:" form, or no comparison at all.
    settings = settings.model_copy(update={"ollama_model_digest": expected})

    check = by_name(required_checks(settings, Services().client()))["Answer model"]

    assert check.status == "ok"
    assert ("build" in check.detail) == bool(expected)


def test_missing_digest_in_the_model_list_is_a_warning(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "qdrant.test":
            return httpx.Response(200, text="ready")
        body = {"/api/version": {"version": "0.40.21"}, "/api/tags": {"models": [{"name": MODEL}]}}
        return httpx.Response(200, json=body[request.url.path])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    check = by_name(required_checks(settings, client))["Answer model"]

    assert check.status == "warning" and "build unknown" in check.detail


def test_run_measures_the_sample_answer_with_a_different_build(settings):
    settings = settings.model_copy(update={"ollama_model_digest": "a" * 64})
    lines = []

    code = run(settings, Services().client(), make_chat(FakeOllama()), lines.append)

    assert code == 0
    assert any(line.startswith("[warning] Answer model") for line in lines)
    assert any("Sample answer" in line for line in lines)


def test_untagged_model_matches_its_latest_tag(settings):
    services = Services()
    services.models = ["mistral:latest"]
    settings = settings.model_copy(update={"ollama_model": "mistral"})

    assert by_name(required_checks(settings, services.client()))["Answer model"].status == "ok"


def test_require_ready_lists_every_failure_with_its_hint(settings, tmp_path):
    services = Services()
    services.qdrant = False
    services.ollama_ports = set()
    settings = settings.model_copy(update={"docling_models_path": tmp_path / "missing"})

    with pytest.raises(StartupCheckError) as raised:
        require_ready(settings, services.client())

    message = str(raised.value)
    assert message.startswith("Start-up check failed:")
    for expected in ("- Docling models:", "- Qdrant:", "- Ollama:", "docker compose up -d"):
        assert expected in message
    assert "python -m docugraph.startup_check" in message


# --- measurements ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size_vram", "status", "text"),
    [
        (4 * GIB, "ok", "100% of the model in GPU memory"),
        (int(2.4 * GIB), "warning", "40% runs on the CPU"),
        (0, "warning", "runs on the CPU only"),
    ],
)
def test_gpu_share_comes_from_the_loaded_model(settings, size_vram, status, text):
    check = gpu_share_check(settings, [loaded(model="other:1b"), loaded(size_vram=size_vram)])

    assert check.status == status
    assert text in check.detail
    if status == "warning":
        # Smaller model or context are offered only with the comparability caveat.
        assert QUALITY_NOTE in check.hint


def test_gpu_share_is_unknown_when_the_model_is_not_loaded(settings):
    check = gpu_share_check(settings, [loaded(model="other:1b")])

    assert check.status == "warning"
    assert "share unknown" in check.detail


def test_slow_sample_answer_suggests_a_longer_timeout():
    assert sample_answer_check(result(elapsed=20.0), 180.0).status == "ok"

    slow = sample_answer_check(result(elapsed=120.0, load=100.0), 180.0)

    assert slow.status == "warning"
    assert "DOCUGRAPH_OLLAMA_TIMEOUT_SECONDS (180 s)" in slow.hint
    assert "model load 100.0 s" in slow.detail


def test_sample_request_uses_the_configured_model_settings(settings):
    ollama = FakeOllama(content="OK")

    checks = by_name(measurement_checks(settings, Services().client(), make_chat(ollama)))

    (request,) = ollama.requests
    assert request["options"]["num_ctx"] == 8192
    assert checks["Sample answer"].status == "ok"
    assert checks["GPU share"].status == "ok"


def test_failed_sample_request_is_an_error(settings):
    ollama = FakeOllama(content="OK")
    ollama.status = 500

    (check,) = measurement_checks(settings, Services().client(), make_chat(ollama))

    assert check.status == "error"
    assert "HTTP 500" in check.detail


# --- command ---------------------------------------------------------------------------


def test_command_prints_every_check_and_passes_on_a_ready_machine(settings):
    lines = []

    code = run(settings, Services().client(), make_chat(FakeOllama(content="OK")), lines.append)

    assert code == 0
    output = "\n".join(lines)
    assert "[ok]      Sample answer: answered in" in output
    assert "[ok]      GPU share: 100%" in output
    assert lines[-1] == "All required checks passed."
    assert output.isascii()


def test_command_skips_measuring_and_fails_without_ollama(settings):
    services = Services()
    services.ollama_ports = set()
    ollama = FakeOllama(content="OK")
    lines = []

    code = run(settings, services.client(), make_chat(ollama), lines.append)

    assert code == 1
    assert ollama.requests == []
    assert "[error]   Ollama: not reachable" in "\n".join(lines)
    assert "          -> Start Ollama" in "\n".join(lines)
    assert lines[-1] == "1 check(s) failed."


# --- backend startup -------------------------------------------------------------------


def closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_backend_refuses_to_start_before_creating_anything(tmp_path):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        database_url=f"sqlite:///{(tmp_path / 'data' / 'db.sqlite3').as_posix()}",
        docling_models_path=tmp_path / "missing-docling",
        embedding_model_path=tmp_path / "missing-e5",
        qdrant_url=f"http://127.0.0.1:{closed_port()}",
        ollama_url=f"http://127.0.0.1:{closed_port()}",
    )

    with pytest.raises(StartupCheckError, match="- Ollama: not reachable"):
        next(build_services(settings))
    assert not (tmp_path / "data").exists()


def failing(error):
    def factory(settings):
        raise error
        yield  # a generator, like build_services

    return factory


def startup_messages(app) -> list[dict]:
    """Drive the ASGI lifespan startup as uvicorn does and collect what the app sends."""
    sent = []

    async def receive():
        return {"type": "lifespan.startup"}

    async def send(message):
        sent.append(message)

    async def start():
        scope = {"type": "lifespan", "asgi": {"version": "3.0"}, "state": {}}
        with pytest.raises(Exception):  # noqa: B017 - the app re-raises; uvicorn ignores it
            await app(scope, receive, send)

    asyncio.run(start())
    return sent


def test_failed_startup_check_is_reported_without_a_traceback():
    error = StartupCheckError("Start-up check failed:\n- Ollama: not reachable at http://x.")

    (message,) = startup_messages(create_app(Settings(_env_file=None), failing(error)))

    assert message == {"type": "lifespan.startup.failed", "message": str(error)}


def test_other_startup_errors_keep_their_traceback():
    app = create_app(Settings(_env_file=None), failing(RuntimeError("database is unusable")))

    (message,) = startup_messages(app)

    assert message["type"] == "lifespan.startup.failed"
    assert "Traceback" in message["message"] and "database is unusable" in message["message"]


def test_test_client_sees_the_startup_check_error():
    app = create_app(Settings(_env_file=None), failing(StartupCheckError("not ready")))

    with pytest.raises(StartupCheckError, match="not ready"), TestClient(app):
        pass


@pytest.mark.parametrize("endpoint", ["/api/version", "/api/tags", "/api/ps"])
@pytest.mark.parametrize("failure", ["http", "timeout", "json", "shape", "fields"])
def test_ollama_endpoint_failures_are_reported_without_crashing(settings, endpoint, failure):
    services = Services()

    def handler(request):
        if request.url.path != endpoint:
            return services.handler(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("slow")
        if failure == "http":
            return httpx.Response(500, json={"error": "starting"})
        if failure == "json":
            return httpx.Response(200, text="not JSON")
        if failure == "shape":
            return httpx.Response(200, json=[])
        return httpx.Response(200, json={"version": 1, "models": [{"name": 1, "model": 1}]})

    ollama = FakeOllama(content="OK")
    lines = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        code = run(settings, client, make_chat(ollama), lines.append)
        if endpoint != "/api/ps":
            with pytest.raises(StartupCheckError):
                require_ready(settings, client)
    output = "\n".join(lines)
    if endpoint == "/api/ps":
        assert code == 0
        assert "[warning] GPU share:" in output
        assert "GPU share is unknown" in output
        assert len(ollama.requests) == 1
    else:
        assert code == 1
        assert "[error]" in output
        assert ollama.requests == []
    if failure == "http":
        assert "HTTP 500" in output
    elif failure == "timeout":
        assert "request timed out" in output
    else:
        assert "invalid response" in output


@pytest.mark.parametrize("sizes", [{"size": "bad"}, {"size_vram": None}, {"size": -1}])
def test_invalid_gpu_sizes_are_a_warning(settings, sizes):
    services = Services()
    services.running = [{**loaded(), **sizes}]
    checks = by_name(measurement_checks(settings, services.client(), make_chat(FakeOllama("OK"))))
    assert checks["Sample answer"].status == "ok"
    assert checks["GPU share"].status == "warning"
