"""Start-up check: are the local models and services ready, and how fast does Ollama answer?

Run `uv run python -m docugraph.startup_check` on a new machine. It prints one line per check
with a hint for each problem and exits with 1 if a required check fails. The backend runs the
required checks (no sample request) at startup and refuses to start if one fails.

Quality-relevant settings (model, num_ctx, temperature, retrieval) stay project defaults, so
evaluation results remain comparable; the hints change them only as a last resort and say so.
"""

import logging
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

import httpx

from docugraph.config import Settings
from docugraph.errors import ServiceError
from docugraph.generation.ollama import ChatMessage, ChatResult, OllamaChat

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_PORT = 11434
CHECK_TIMEOUT_SECONDS = 5.0
CHECK_COMMAND = "uv run python -m docugraph.startup_check"
SAMPLE_QUESTION = "Reply with the word OK."
QUALITY_NOTE = (
    "A smaller DOCUGRAPH_OLLAMA_MODEL or DOCUGRAPH_OLLAMA_NUM_CTX would need less, but both "
    "are quality settings: results would no longer be comparable with the documented evaluation."
)


class StartupCheckError(RuntimeError):
    """A required model or service is not ready; the message lists what to do."""


def _ollama_json(client: httpx.Client, url: str) -> dict:
    """Read a successful JSON object, without accepting error responses as readiness."""
    response = client.get(url)
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, dict):
        raise ValueError("expected a JSON object")
    return body


def _models(body: dict) -> list[dict]:
    models = body.get("models")
    if not isinstance(models, list) or any(not isinstance(model, dict) for model in models):
        raise ValueError("expected a models list of objects")
    return models


def _failure_detail(error: Exception, url: str) -> str:
    if isinstance(error, httpx.TimeoutException):
        return f"request timed out at {url}"
    if isinstance(error, httpx.TransportError):
        return f"not reachable at {url}"
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code} at {url}"
    return f"invalid response at {url}"


@dataclass(frozen=True)
class Check:
    name: str
    status: Literal["ok", "warning", "error"]
    detail: str
    hint: str = ""


def model_folder_checks(settings: Settings) -> list[Check]:
    folders = [
        ("Docling models", settings.docling_models_path),
        ("Embedding model", settings.embedding_model_path),
    ]
    if settings.rerank:
        folders.append(("Reranker model", settings.reranker_model_path))
    return [
        Check(name, "ok", str(path))
        if path.is_dir()
        else Check(
            name,
            "error",
            f"folder not found: {path}",
            "Download the models as described in docs/setup.md (Downloading the Models).",
        )
        for name, path in folders
    ]


def qdrant_check(settings: Settings, client: httpx.Client) -> Check:
    try:
        response = client.get(f"{settings.qdrant_url.rstrip('/')}/readyz")
    except httpx.TransportError:
        return Check(
            "Qdrant",
            "error",
            f"not reachable at {settings.qdrant_url}",
            "If Qdrant was started just now, it may still be loading its collections: wait a "
            "few seconds and try again. Otherwise start Docker Desktop and run "
            "`docker compose up -d`, or check DOCUGRAPH_QDRANT_URL.",
        )
    if response.is_error:
        return Check(
            "Qdrant",
            "error",
            f"not ready (HTTP {response.status_code})",
            "Wait a moment and run the check again.",
        )
    return Check("Qdrant", "ok", f"ready at {settings.qdrant_url}")


def _on_default_port(url: str) -> str | None:
    """The same Ollama address on the default port, or None if it already uses it."""
    parts = urlsplit(url)
    if parts.port == DEFAULT_OLLAMA_PORT:
        return None
    return urlunsplit(parts._replace(netloc=f"{parts.hostname}:{DEFAULT_OLLAMA_PORT}"))


def _answers(client: httpx.Client, url: str) -> bool:
    try:
        version = _ollama_json(client, f"{url}/api/version").get("version")
        return isinstance(version, str) and bool(version.strip())
    except (httpx.HTTPError, ValueError):
        return False


def ollama_checks(settings: Settings, client: httpx.Client) -> list[Check]:
    """Ollama reachable at the configured URL and the answer model pulled."""
    url = settings.ollama_url.rstrip("/")
    try:
        version = _ollama_json(client, f"{url}/api/version").get("version")
        if not isinstance(version, str) or not version.strip():
            raise ValueError("expected a version string")
    except (httpx.HTTPError, ValueError) as error:
        default = _on_default_port(url)
        if default and _answers(client, default):
            hint = (
                f"Ollama answers at {default} instead. Point DOCUGRAPH_OLLAMA_URL there, or "
                "make Ollama listen on the configured port with OLLAMA_HOST. The Ollama desktop "
                "app's 'Expose Ollama to the network' setting can override the port from "
                "OLLAMA_HOST; with OLLAMA_HOST=0.0.0.0:<port> the network access stays."
            )
        else:
            hint = "Start Ollama (desktop app or `ollama serve`), or check DOCUGRAPH_OLLAMA_URL."
        return [Check("Ollama", "error", _failure_detail(error, url), hint)]
    checks = [Check("Ollama", "ok", f"reachable at {url} (version {version})")]
    tags_url = f"{url}/api/tags"
    try:
        models = _models(_ollama_json(client, tags_url))
        if any(not isinstance(model.get("name"), str) or not model["name"] for model in models):
            raise ValueError("expected model names")
    except (httpx.HTTPError, ValueError) as error:
        return checks + [
            Check(
                "Answer model",
                "error",
                _failure_detail(error, tags_url),
                "Could not inspect the pulled models. Check Ollama and run the check again.",
            )
        ]
    wanted = settings.ollama_model
    pulled = [model for model in models if model["name"] in (wanted, f"{wanted}:latest")]
    if not pulled:
        checks.append(
            Check(
                "Answer model",
                "error",
                f"{wanted} is not pulled",
                f"Run `ollama pull {wanted}`, or set DOCUGRAPH_OLLAMA_MODEL to a pulled model.",
            )
        )
        return checks
    checks.append(model_build_check(settings, pulled))
    return checks


def _digest(model: dict) -> str:
    digest = model.get("digest")
    return digest.removeprefix("sha256:").lower() if isinstance(digest, str) else ""


def model_build_check(settings: Settings, pulled: list[dict]) -> Check:
    """Is the pulled build of the answer model the documented one?

    An Ollama tag can move to a new build; `ollama pull` then replaces the local copy. A
    different build is a warning, not an error: it runs, but its results are not comparable
    with the documented evaluation.
    """
    wanted = settings.ollama_model
    expected = settings.ollama_model_digest.removeprefix("sha256:").lower()
    digests = [_digest(model) for model in pulled]
    # A prefix is enough: `ollama list` shows the first 12 characters as the model ID.
    if not expected or any(digest.startswith(expected) for digest in digests if digest):
        build = f" (build {expected[:12]})" if expected else ""
        return Check("Answer model", "ok", f"{wanted} is pulled{build}")
    found = ", ".join(d[:12] for d in digests if d) or "unknown"
    return Check(
        "Answer model",
        "warning",
        f"{wanted} is pulled as build {found}, not the documented build {expected[:12]}",
        "The tag now points to a different build. Answers can differ from the documented "
        "evaluation (docs/models.md). To use this build deliberately, set "
        "DOCUGRAPH_OLLAMA_MODEL_DIGEST to its ID from `ollama list` and evaluate it again.",
    )


def sample_answer_check(result: ChatResult, timeout_seconds: float) -> Check:
    detail = (
        f"answered in {result.elapsed_seconds:.1f} s (model load {result.load_seconds:.1f} s); "
        "real questions take longer because they include the retrieved sources"
    )
    if result.elapsed_seconds > timeout_seconds / 2:
        return Check(
            "Sample answer",
            "warning",
            detail,
            f"Close to DOCUGRAPH_OLLAMA_TIMEOUT_SECONDS ({timeout_seconds:.0f} s); raise it in "
            ".env (a performance setting).",
        )
    return Check("Sample answer", "ok", detail)


def gpu_share_check(settings: Settings, running: list[dict]) -> Check:
    """How much of the loaded answer model is in GPU memory, from Ollama's /api/ps."""
    model = next((m for m in running if m.get("model") == settings.ollama_model), None)
    if model is None or not model.get("size"):
        return Check("GPU share", "warning", "the answer model is not loaded; share unknown")
    share = model.get("size_vram", 0) / model["size"]
    gib = 1 << 30
    detail = (
        f"{share:.0%} of the model in GPU memory ({model.get('size_vram', 0) / gib:.1f} of "
        f"{model['size'] / gib:.1f} GiB, context {model.get('context_length', '?')})"
    )
    if share >= 0.999:
        return Check("GPU share", "ok", detail)
    where = "runs on the CPU only" if share == 0 else f"{1 - share:.0%} runs on the CPU"
    return Check(
        "GPU share",
        "warning",
        f"{detail}; {where}",
        "Answers will be slower. Close other programs that use GPU memory and run the check "
        f"again. {QUALITY_NOTE}",
    )


def measurement_checks(settings: Settings, client: httpx.Client, chat: OllamaChat) -> list[Check]:
    """One timed sample request with the configured settings, then the GPU share."""
    try:
        result = chat.chat([ChatMessage(role="user", content=SAMPLE_QUESTION)])
    except ServiceError as error:
        return [Check("Sample answer", "error", str(error))]
    ps_url = f"{settings.ollama_url.rstrip('/')}/api/ps"
    try:
        running = _models(_ollama_json(client, ps_url))
        for model in running:
            if not isinstance(model.get("model"), str):
                raise ValueError("expected a model name")
            for field in ("size", "size_vram"):
                value = model.get(field)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError("expected nonnegative model sizes")
        gpu_check = gpu_share_check(settings, running)
    except (httpx.HTTPError, ValueError) as error:
        gpu_check = Check(
            "GPU share",
            "warning",
            _failure_detail(error, ps_url),
            "The sample answered, but GPU share is unknown. Run the check again.",
        )
    return [
        sample_answer_check(result, settings.ollama_timeout_seconds),
        gpu_check,
    ]


def required_checks(settings: Settings, client: httpx.Client) -> list[Check]:
    """The fast checks the backend needs to start; no model is loaded."""
    return [*model_folder_checks(settings), qdrant_check(settings, client)] + ollama_checks(
        settings, client
    )


def require_ready(settings: Settings, client: httpx.Client | None = None) -> None:
    """Log warnings with hints; raise StartupCheckError for failed required checks."""
    owned = client is None
    client = client or httpx.Client(timeout=CHECK_TIMEOUT_SECONDS)
    try:
        checks = required_checks(settings, client)
    finally:
        if owned:
            client.close()
    for check in checks:
        if check.status == "warning":
            logger.warning("%s", format_check(check))
    failed = [c for c in checks if c.status == "error"]
    if failed:
        lines = [f"- {c.name}: {c.detail}. {c.hint}".rstrip() for c in failed]
        raise StartupCheckError(
            "Start-up check failed:\n" + "\n".join(lines) + f"\nDetails: `{CHECK_COMMAND}`."
        )


def format_check(check: Check) -> str:
    # ASCII only: the Windows console may not encode other characters.
    line = f"[{check.status}]".ljust(10) + f"{check.name}: {check.detail}"
    return line + (f"\n          -> {check.hint}" if check.hint else "")


def run(
    settings: Settings,
    client: httpx.Client,
    chat: OllamaChat,
    write: Callable[[str], None] = print,
) -> int:
    """Run all checks and print them; 1 if a required check failed."""
    write("DocuGraph AI start-up check")
    checks = required_checks(settings, client)
    for check in checks:
        write(format_check(check))
    if all(c.status != "error" for c in checks if c.name in ("Ollama", "Answer model")):
        for check in measurement_checks(settings, client, chat):
            checks.append(check)
            write(format_check(check))
    failed = sum(c.status == "error" for c in checks)
    write(f"{failed} check(s) failed." if failed else "All required checks passed.")
    return 1 if failed else 0


def main() -> int:
    settings = Settings()
    chat = OllamaChat.from_settings(settings)
    with httpx.Client(timeout=CHECK_TIMEOUT_SECONDS) as client:
        try:
            return run(settings, client, chat)
        finally:
            chat.close()


if __name__ == "__main__":
    sys.exit(main())
