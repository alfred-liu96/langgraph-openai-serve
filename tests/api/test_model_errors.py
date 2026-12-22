"""Upstream model errors reach clients as OpenAI errors, not 500s."""

import logging

import httpx2
import pytest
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
from langgraph.graph import StateGraph
from openai import (
    APIStatusError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
)
from starlette import status

from langgraph_openai_serve import GraphConfig, GraphRegistry, InvalidRequestError
from tests.graph.support.schemas import MessageState

_UPSTREAM_MESSAGE = "image_url does not contain a decodable image."
_UPSTREAM_BODY: dict[str, object] = {
    "error": {
        "message": _UPSTREAM_MESSAGE,
        "type": "invalid_request_error",
        "param": "image_url",
        "code": None,
    }
}
_SERVER_ERROR = {
    "message": "Internal server error",
    "type": "server_error",
    "param": None,
    "code": None,
}


class OpenAIInvalidRequestError(BadRequestError, ModelInvalidRequestError):
    """The mix-in langchain-openai raises; it is not an LGOS dependency."""


def _upstream_response(status_code: int, body: dict[str, object]) -> httpx2.Response:
    request = httpx2.Request("POST", "http://upstream.test/v1/chat/completions")
    return httpx2.Response(status_code, request=request, json=body)


def _openai_error(
    error_class: type[APIStatusError],
    status_code: int = status.HTTP_400_BAD_REQUEST,
    body: dict[str, object] | None = None,
) -> Exception:
    error_body = _UPSTREAM_BODY if body is None else body
    return error_class(
        _UPSTREAM_MESSAGE,
        response=_upstream_response(status_code, error_body),
        body=error_body,
    )


async def _error_response(
    openai_client: AsyncOpenAI,
    graph_registry: GraphRegistry,
    exc: Exception,
) -> httpx2.Response:
    def fail(_state: MessageState) -> MessageState:
        raise exc

    graph_registry.graphs["upstream"] = GraphConfig(
        graph=StateGraph(MessageState)
        .add_node("fail", fail)
        .set_entry_point("fail")
        .compile(),
        description="DUMMY",
    )
    with pytest.raises(APIStatusError) as exc_info:
        await openai_client.chat.completions.create(
            model="upstream",
            messages=[{"role": "user", "content": "Hello"}],
        )
    return exc_info.value.response


def _http_request_failures(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.getMessage() == "http.request.failed"
    ]


@pytest.mark.parametrize(
    ("make_error", "expected_status", "expected_error"),
    [
        pytest.param(
            lambda: _openai_error(OpenAIInvalidRequestError),
            status.HTTP_400_BAD_REQUEST,
            {
                "message": _UPSTREAM_MESSAGE,
                "type": "invalid_request_error",
                "param": "image_url",
                "code": None,
            },
            id="langchain-openai",
        ),
        pytest.param(
            lambda: _openai_error(BadRequestError),
            status.HTTP_400_BAD_REQUEST,
            {
                "message": _UPSTREAM_MESSAGE,
                "type": "invalid_request_error",
                "param": "image_url",
                "code": None,
            },
            id="openai-sdk",
        ),
        pytest.param(
            lambda: ModelInvalidRequestError("provider rejected the input"),
            status.HTTP_400_BAD_REQUEST,
            {
                "message": "provider rejected the input",
                "type": "invalid_request_error",
                "param": None,
                "code": None,
            },
            id="without-body",
        ),
        pytest.param(
            lambda: ModelNotFoundError("no such model"),
            status.HTTP_404_NOT_FOUND,
            {
                "message": "no such model",
                "type": "invalid_request_error",
                "param": None,
                "code": None,
            },
            id="not-found",
        ),
        pytest.param(
            lambda: ModelRateLimitError("slow down"),
            status.HTTP_429_TOO_MANY_REQUESTS,
            {
                "message": "slow down",
                "type": "rate_limit_error",
                "param": None,
                "code": None,
            },
            id="rate-limit",
        ),
    ],
)
async def test_upstream_client_errors_keep_their_detail(
    openai_client: AsyncOpenAI,
    graph_registry: GraphRegistry,
    make_error,
    expected_status: int,
    expected_error: dict[str, object],
) -> None:
    response = await _error_response(openai_client, graph_registry, make_error())

    assert response.status_code == expected_status
    assert response.json()["error"] == {**expected_error, "misalignment": None}


@pytest.mark.parametrize(
    ("make_error", "expected_status"),
    [
        pytest.param(
            lambda: ModelAuthenticationError("bad key"),
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            id="authentication",
        ),
        pytest.param(
            lambda: ModelPermissionDeniedError("forbidden"),
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            id="permission-denied",
        ),
        pytest.param(
            lambda: ModelAPIError("provider failed"),
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            id="api-error",
        ),
        pytest.param(
            lambda: ModelConnectionError("connection refused"),
            status.HTTP_502_BAD_GATEWAY,
            id="connection",
        ),
        pytest.param(
            lambda: ModelTimeoutError("timed out"),
            status.HTTP_504_GATEWAY_TIMEOUT,
            id="timeout",
        ),
        # The client cannot fix LGOS's upstream credentials, and OpenAI puts a
        # prefix of the rejected key in this message.
        pytest.param(
            lambda: _openai_error(
                AuthenticationError,
                status.HTTP_401_UNAUTHORIZED,
                {"error": {"message": "Incorrect API key provided: sk-secret"}},
            ),
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            id="upstream-credentials",
        ),
        pytest.param(
            lambda: _openai_error(
                InternalServerError,
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                {"error": {"message": "gateway exploded"}},
            ),
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            id="upstream-failure",
        ),
    ],
)
async def test_upstream_server_errors_stay_opaque(
    openai_client: AsyncOpenAI,
    graph_registry: GraphRegistry,
    make_error,
    expected_status: int,
) -> None:
    response = await _error_response(openai_client, graph_registry, make_error())

    assert response.status_code == expected_status
    assert response.json()["error"] == {**_SERVER_ERROR, "misalignment": None}


async def test_upstream_client_error_is_logged(
    openai_client: AsyncOpenAI,
    graph_registry: GraphRegistry,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="langgraph_openai_serve")

    await _error_response(
        openai_client,
        graph_registry,
        _openai_error(OpenAIInvalidRequestError),
    )

    (record,) = _http_request_failures(caplog)
    assert record.levelno == logging.WARNING
    assert record.__dict__["request_id"]
    assert record.__dict__["http.response.status_code"] == status.HTTP_400_BAD_REQUEST
    assert record.__dict__["upstream.status_code"] == status.HTTP_400_BAD_REQUEST
    assert record.__dict__["upstream.error.param"] == "image_url"
    assert record.__dict__["error.type"].endswith("OpenAIInvalidRequestError")


async def test_lgos_rejected_request_is_logged(
    openai_client: AsyncOpenAI,
    graph_registry: GraphRegistry,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="langgraph_openai_serve")

    response = await _error_response(
        openai_client,
        graph_registry,
        InvalidRequestError("The model is not available.", param="model"),
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    (record,) = _http_request_failures(caplog)
    assert record.levelno == logging.WARNING
    assert record.__dict__["http.response.status_code"] == status.HTTP_400_BAD_REQUEST
    assert record.__dict__["error.type"].endswith("InvalidRequestError")
    assert "upstream.status_code" not in record.__dict__
