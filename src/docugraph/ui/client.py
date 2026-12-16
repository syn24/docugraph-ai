"""HTTP client for the backend API, used by the Streamlit UI."""

from typing import Any
from urllib.parse import quote

import httpx

# Uploads only register the file; the import itself runs in the backend afterwards.
UPLOAD_TIMEOUT_SECONDS = 120.0
DEFAULT_TIMEOUT_SECONDS = 15.0
# Finish before the document panel's 2 s refresh can interrupt an unavailable request.
DOCUMENT_LIST_TIMEOUT_SECONDS = 1.0
# Answers wait for the local model. Longer than the backend's Ollama timeout (180 s by
# default), so that a slow model is reported by the backend with its own message.
QUESTION_TIMEOUT_SECONDS = 240.0


class ApiError(Exception):
    """A failed API call, with a message that can be shown to the user as it is."""

    def __init__(self, message: str, code: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code

    @property
    def backend_unavailable(self) -> bool:
        """The backend did not answer at all, for example because it is still starting."""
        return self.code in {"api_unreachable", "api_timeout"}


class ApiClient:
    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    @classmethod
    def for_url(cls, base_url: str) -> "ApiClient":
        return cls(httpx.Client(base_url=base_url, timeout=DEFAULT_TIMEOUT_SECONDS))

    def upload(self, filename: str, content: bytes) -> dict[str, Any]:
        """Start the import of a PDF; returns the document and whether it was a duplicate."""
        files = {"file": (filename, content, "application/pdf")}
        return self._request("POST", "/documents", files=files, timeout=UPLOAD_TIMEOUT_SECONDS)

    def list_documents(self) -> list[dict[str, Any]]:
        return self._request("GET", "/documents", timeout=DOCUMENT_LIST_TIMEOUT_SECONDS)

    def ask(self, question: str, document_ids: list[str]) -> dict[str, Any]:
        """Answer from the given documents; an empty list searches none."""
        body = {"question": question, "document_ids": list(document_ids)}
        return self._request("POST", "/questions", json=body, timeout=QUESTION_TIMEOUT_SECONDS)

    def list_runs(self) -> list[dict[str, Any]]:
        """Stored evaluation runs, newest first."""
        return self._request("GET", "/evaluation/runs")

    def get_run(self, run_id: str) -> dict[str, Any]:
        return self._request("GET", f"/evaluation/runs/{quote(run_id, safe='')}")

    def run_cases_csv(self, run_id: str) -> bytes:
        return self._send("GET", f"/evaluation/runs/{quote(run_id, safe='')}/cases.csv").content

    def close(self) -> None:
        self._client.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        return self._send(method, path, **kwargs).json()

    def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.TimeoutException as error:
            # On Windows an unavailable port can time out before connection is established.
            if isinstance(error, httpx.ConnectTimeout):
                raise self._unreachable_error() from error
            raise ApiError(
                f"The backend API did not answer in time ({type(error).__name__}).",
                "api_timeout",
            ) from error
        except httpx.TransportError as error:
            raise self._unreachable_error() from error
        if response.is_error:
            raise _error_from(response)
        return response

    def _unreachable_error(self) -> ApiError:
        return ApiError(
            f"The backend API is not reachable at {self._client.base_url}. If it was "
            "started just now, it may still be starting. Otherwise start it with "
            "`uv run uvicorn docugraph.api.app:app` or check DOCUGRAPH_API_URL.",
            "api_unreachable",
        )


def _error_from(response: httpx.Response) -> ApiError:
    """Use the API's error body (code, message); fall back to the HTTP status."""
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and isinstance(body.get("message"), str):
        return ApiError(body["message"], str(body.get("code", "error")), response.status_code)
    return ApiError(
        f"The backend API returned HTTP {response.status_code}.", "error", response.status_code
    )
