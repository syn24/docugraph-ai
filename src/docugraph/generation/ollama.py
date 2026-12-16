"""Minimal client for Ollama's chat endpoint with the per-request limits of the baseline."""

import logging
import time
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from docugraph.config import Settings
from docugraph.errors import ServiceResponseError, from_transport_error

logger = logging.getLogger(__name__)


class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: str
    content: str


class _ChatResponse(BaseModel):
    """The fields of Ollama's /api/chat response that the application uses."""

    message: ChatMessage
    done_reason: str | None = None
    prompt_eval_count: int = 0
    eval_count: int = 0
    load_duration: int = 0  # nanoseconds


class ChatResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    done_reason: str | None
    prompt_tokens: int
    output_tokens: int
    load_seconds: float
    elapsed_seconds: float

    @property
    def truncated(self) -> bool:
        """The answer stopped at num_predict and may be incomplete."""
        return self.done_reason == "length"


class OllamaChat:
    def __init__(
        self,
        client: httpx.Client,
        model: str,
        num_ctx: int,
        num_predict: int,
        temperature: float,
        seed: int,
        keep_alive: str,
    ) -> None:
        self._client = client
        self.model = model
        self._num_ctx = num_ctx
        self._num_predict = num_predict
        self._temperature = temperature
        self._seed = seed
        self._keep_alive = keep_alive

    @classmethod
    def from_settings(cls, settings: Settings) -> "OllamaChat":
        client = httpx.Client(base_url=settings.ollama_url, timeout=settings.ollama_timeout_seconds)
        return cls(
            client,
            settings.ollama_model,
            settings.ollama_num_ctx,
            settings.ollama_num_predict,
            settings.ollama_temperature,
            settings.ollama_seed,
            settings.ollama_keep_alive,
        )

    def chat(
        self, messages: list[ChatMessage], response_schema: dict[str, Any] | None = None
    ) -> ChatResult:
        """One non-streaming request. Thinking is off: it multiplied run time in Step 4.

        With a JSON schema, Ollama constrains the reply to JSON of that shape; the caller
        still validates it, because a reply cut at num_predict is incomplete JSON.
        """
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [m.model_dump() for m in messages],
            "stream": False,
            "think": False,
            "keep_alive": self._keep_alive,
            # Always set num_ctx: the server default may not fit into VRAM.
            "options": {
                "num_ctx": self._num_ctx,
                "num_predict": self._num_predict,
                "temperature": self._temperature,
                "seed": self._seed,
            },
        }
        if response_schema is not None:
            body["format"] = response_schema
        start = time.perf_counter()
        data = self._post_chat(body)
        result = ChatResult(
            text=data.message.content.strip(),
            done_reason=data.done_reason,
            prompt_tokens=data.prompt_eval_count,
            output_tokens=data.eval_count,
            load_seconds=data.load_duration / 1e9,
            elapsed_seconds=time.perf_counter() - start,
        )
        # Ollama shortens prompts that exceed num_ctx without an error; this may drop sources.
        if result.prompt_tokens + self._num_predict > self._num_ctx:
            logger.warning(
                "Prompt of %s tokens plus %s answer tokens exceeds num_ctx %s",
                result.prompt_tokens,
                self._num_predict,
                self._num_ctx,
            )
        return result

    def _post_chat(self, body: dict[str, Any]) -> _ChatResponse:
        """Send the request; failures become ServiceErrors with a message for the user."""
        try:
            response = self._client.post("/api/chat", json=body)
        except httpx.TransportError as error:
            logger.warning("Ollama request failed: %r", error)
            raise from_transport_error(
                "Ollama",
                error,
                f"Check that Ollama is running at {self._client.base_url}.",
                "The model may still be loading; try again or raise "
                "DOCUGRAPH_OLLAMA_TIMEOUT_SECONDS.",
            ) from error
        if response.is_error:
            # Ollama explains errors in an "error" field, e.g. "model 'x' not found".
            try:
                payload = response.json()
            except ValueError:
                payload = None
            detail = (payload.get("error") if isinstance(payload, dict) else None) or response.text
            message = f"Ollama returned HTTP {response.status_code}: {detail[:300]}"
            if response.status_code == 404:
                message += (
                    f". Pull the model with `ollama pull {self.model}` "
                    "or set DOCUGRAPH_OLLAMA_MODEL."
                )
            raise ServiceResponseError("Ollama", message)
        try:
            return _ChatResponse.model_validate(response.json())
        except (ValueError, ValidationError) as error:
            raise ServiceResponseError(
                "Ollama", "Ollama returned an unexpected response"
            ) from error

    def close(self) -> None:
        self._client.close()
