"""Map upstream model errors to the OpenAI error response LGOS returns."""

from openai import APIStatusError
from openai.types.shared import ErrorObject
from starlette import status

try:  # langchain-core 1.6 added the ModelError family; LGOS's floor is older.
    from langchain_core.exceptions import (
        ModelAPIError,
        ModelAuthenticationError,
        ModelConnectionError,
        ModelInvalidRequestError,
        ModelNotFoundError,
        ModelPermissionDeniedError,
        ModelRateLimitError,
        ModelTimeoutError,
    )
except ImportError:  # pragma: no cover - only when langchain-core < 1.6 is installed.
    _MODEL_ERROR_RESPONSES: tuple[tuple[type[Exception], int, bool], ...] = ()
else:
    # (exception, status LGOS answers with, whether the upstream message may be
    # returned). Credential and server failures stay opaque 5xx: the client can
    # neither fix nor usefully retry LGOS's own model configuration.
    _MODEL_ERROR_RESPONSES = (
        (ModelInvalidRequestError, status.HTTP_400_BAD_REQUEST, True),
        (ModelNotFoundError, status.HTTP_404_NOT_FOUND, True),
        (ModelRateLimitError, status.HTTP_429_TOO_MANY_REQUESTS, True),
        (ModelAuthenticationError, status.HTTP_500_INTERNAL_SERVER_ERROR, False),
        (ModelPermissionDeniedError, status.HTTP_500_INTERNAL_SERVER_ERROR, False),
        (ModelAPIError, status.HTTP_500_INTERNAL_SERVER_ERROR, False),
        (ModelConnectionError, status.HTTP_502_BAD_GATEWAY, False),
        (ModelTimeoutError, status.HTTP_504_GATEWAY_TIMEOUT, False),
    )

# Every class here always classifies, which is what lets the error handler
# register them without Starlette re-raising them as unhandled failures.
UPSTREAM_ERROR_CLASSES: tuple[type[Exception], ...] = (
    *(error_class for error_class, _, _ in _MODEL_ERROR_RESPONSES),
    APIStatusError,
)

_UPSTREAM_CLIENT_STATUSES = frozenset(
    {
        status.HTTP_400_BAD_REQUEST,
        status.HTTP_404_NOT_FOUND,
        status.HTTP_429_TOO_MANY_REQUESTS,
    }
)


def classify_upstream_error(exc: BaseException) -> tuple[int, ErrorObject] | None:
    """Return the OpenAI error response for a model error, if it is one."""
    for error_class, status_code, expose in _MODEL_ERROR_RESPONSES:
        if isinstance(exc, error_class):
            return _response(status_code, exc, expose=expose)
    # A graph calling the SDK directly, or a provider integration that does not
    # raise the provider-agnostic family, reports the same conditions only
    # through the upstream status. 401 and 403 stay opaque server errors: they
    # would tell the client that its own credentials were rejected.
    if isinstance(exc, APIStatusError):
        status_code = (
            exc.status_code
            if exc.status_code in _UPSTREAM_CLIENT_STATUSES
            else status.HTTP_500_INTERNAL_SERVER_ERROR
        )
        return _response(
            status_code,
            exc,
            expose=status_code != status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    return None


def upstream_error_fields(
    exc: BaseException,
) -> tuple[str | None, str | None, str | None]:
    """Return the message, param, and code of an OpenAI-shaped error body."""
    body = getattr(exc, "body", None)
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return None, None, None
    return (
        _text(error.get("message")),
        _text(error.get("param")),
        _text(error.get("code")),
    )


def upstream_log_fields(exc: BaseException) -> dict[str, object]:
    """Return what the failure record reports about the upstream model call."""
    fields: dict[str, object] = {}
    if isinstance(exc, APIStatusError):
        fields["upstream.status_code"] = exc.status_code
    _, param, code = upstream_error_fields(exc)
    if param is not None:
        fields["upstream.error.param"] = param
    if code is not None:
        fields["upstream.error.code"] = code
    return fields


def _response(
    status_code: int,
    exc: BaseException,
    *,
    expose: bool,
) -> tuple[int, ErrorObject]:
    if not expose:
        return status_code, ErrorObject(
            message="Internal server error",
            type="server_error",
        )
    message, param, code = upstream_error_fields(exc)
    return status_code, ErrorObject(
        message=message or str(exc),
        type=(
            "rate_limit_error"
            if status_code == status.HTTP_429_TOO_MANY_REQUESTS
            else "invalid_request_error"
        ),
        param=param,
        code=code,
    )


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None
