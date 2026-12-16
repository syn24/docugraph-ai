"""One error format for every API error, with a message the UI can show as it is."""

import logging

from fastapi import FastAPI, Request
from fastapi import status as http_status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException

from docugraph.api.imports import InvalidUploadError
from docugraph.errors import ServiceError, ServiceTimeoutError, ServiceUnavailableError
from docugraph.evaluation.results import RunNotFoundError
from docugraph.generation.answer import AnswerFormatError
from docugraph.ingestion.documents import DocumentNotFoundError
from docugraph.vector_store import CollectionNotFoundError, EmbeddingMismatchError

logger = logging.getLogger(__name__)


class FieldError(BaseModel):
    field: str
    message: str


class ErrorResponse(BaseModel):
    # Stable identifier for programs, e.g. "service_unavailable".
    code: str
    message: str
    # The failing service ("Ollama", "Qdrant") for service errors.
    service: str | None = None
    # One entry per invalid field for invalid_input.
    errors: list[FieldError] = []


def _error(status_code: int, code: str, message: str, **fields) -> JSONResponse:
    body = ErrorResponse(code=code, message=message, **fields)
    return JSONResponse(body.model_dump(mode="json"), status_code)


def _service_error(_request: Request, error: ServiceError) -> JSONResponse:
    logger.warning("%s error: %s", error.service, error)
    if isinstance(error, AnswerFormatError):
        status_code, code = http_status.HTTP_502_BAD_GATEWAY, "invalid_model_reply"
    elif isinstance(error, ServiceUnavailableError):
        status_code, code = http_status.HTTP_503_SERVICE_UNAVAILABLE, "service_unavailable"
    elif isinstance(error, ServiceTimeoutError):
        status_code, code = http_status.HTTP_504_GATEWAY_TIMEOUT, "service_timeout"
    else:  # ServiceResponseError: an error reply or a reply that cannot be used
        status_code, code = http_status.HTTP_502_BAD_GATEWAY, "service_error"
    return _error(status_code, code, str(error), service=error.service)


def _invalid_input(_request: Request, error: RequestValidationError) -> JSONResponse:
    errors = [
        FieldError(
            # ("body", "question") -> "question"; a missing upload is ("body", "file").
            field=".".join(str(part) for part in item["loc"][1:]) or str(item["loc"][0]),
            message=item["msg"],
        )
        for item in error.errors()
    ]
    message = "Invalid input: " + "; ".join(f"{e.field}: {e.message}" for e in errors)
    return _error(
        http_status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid_input", message, errors=errors
    )


def _invalid_upload(_request: Request, error: InvalidUploadError) -> JSONResponse:
    return _error(http_status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid_upload", str(error))


def _document_not_found(_request: Request, error: DocumentNotFoundError) -> JSONResponse:
    return _error(
        http_status.HTTP_404_NOT_FOUND, "document_not_found", f"Document not found: {error}"
    )


def _run_not_found(_request: Request, error: RunNotFoundError) -> JSONResponse:
    return _error(http_status.HTTP_404_NOT_FOUND, "run_not_found", f"Run not found: {error}")


def _search_index_error(_request: Request, error: Exception) -> JSONResponse:
    # Completed documents without a usable collection: a setup problem, not a user error.
    logger.error("Search index not usable: %s", error)
    return _error(
        http_status.HTTP_500_INTERNAL_SERVER_ERROR,
        "search_index_error",
        f"The search index cannot be used: {error}",
    )


def _http_error(_request: Request, error: HTTPException) -> JSONResponse:
    # Unknown routes, wrong methods and similar errors raised by FastAPI itself.
    return _error(error.status_code, "http_error", str(error.detail))


def _unexpected(_request: Request, error: Exception) -> JSONResponse:
    logger.exception("Unexpected error", exc_info=error)
    return _error(
        http_status.HTTP_500_INTERNAL_SERVER_ERROR,
        "internal_error",
        "An unexpected error occurred; details are in the server log.",
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ServiceError, _service_error)
    app.add_exception_handler(RequestValidationError, _invalid_input)
    app.add_exception_handler(InvalidUploadError, _invalid_upload)
    app.add_exception_handler(DocumentNotFoundError, _document_not_found)
    app.add_exception_handler(RunNotFoundError, _run_not_found)
    app.add_exception_handler(CollectionNotFoundError, _search_index_error)
    app.add_exception_handler(EmbeddingMismatchError, _search_index_error)
    app.add_exception_handler(HTTPException, _http_error)
    app.add_exception_handler(Exception, _unexpected)
