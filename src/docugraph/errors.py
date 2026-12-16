"""Errors of required services (Ollama, Qdrant), with messages meant for the user."""

import httpx


class ServiceError(RuntimeError):
    """A required service failed; the message says what happened and what to check."""

    def __init__(self, service: str, message: str) -> None:
        super().__init__(message)
        self.service = service


class ServiceUnavailableError(ServiceError):
    """The service cannot be reached."""


class ServiceTimeoutError(ServiceError):
    """The service was reached but did not answer in time."""


class ServiceResponseError(ServiceError):
    """The service answered with an error or with a reply that cannot be used."""


def from_transport_error(
    service: str, error: httpx.TransportError, unreachable_hint: str, timeout_hint: str
) -> ServiceError:
    """Translate an httpx connection or timeout error.

    A connect timeout counts as unreachable: on Windows, a refused connection can surface
    as one. Only a timeout after connecting means the service is slow.
    """
    if isinstance(error, httpx.TimeoutException) and not isinstance(error, httpx.ConnectTimeout):
        return ServiceTimeoutError(service, f"{service} did not answer in time. {timeout_hint}")
    return ServiceUnavailableError(service, f"{service} is not reachable. {unreachable_hint}")
