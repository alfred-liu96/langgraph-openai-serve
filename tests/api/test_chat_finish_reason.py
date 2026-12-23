"""Chat finish_reason reports the final provider outcome."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import pytest
from fastapi import FastAPI
from httpx2 import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph
from openai import AsyncOpenAI

from langgraph_openai_serve import GraphConfig, GraphRegistry, LanggraphOpenaiServe
from tests.graph.support.schemas import MessageState


def _app_returning(message: AIMessage) -> FastAPI:
    async def generate(state: MessageState) -> dict[str, list[AIMessage]]:
        # The reply is fixed; these tests only read its response metadata.
        del state
        return {"messages": [message]}

    graph = (
        StateGraph(MessageState)
        .add_node("generate", generate)
        .set_entry_point("generate")
        .set_finish_point("generate")
        .compile()
    )
    registry = GraphRegistry(
        graphs={"test": GraphConfig(graph=graph, description="Report finish reasons.")}
    )
    return LanggraphOpenaiServe(registry=registry).bind_openai_api().app


@asynccontextmanager
async def _client(app: FastAPI) -> AsyncGenerator[AsyncOpenAI]:
    async with (
        AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as http_client,
        AsyncOpenAI(
            api_key="test",
            base_url="http://test/v1",
            http_client=http_client,
            max_retries=0,
        ) as client,
    ):
        yield client


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        pytest.param({"finish_reason": "length"}, "length", id="truncated"),
        pytest.param(
            {"finish_reason": "content_filter"}, "content_filter", id="filtered"
        ),
        pytest.param({"finish_reason": "stop"}, "stop", id="completed"),
        pytest.param({}, "stop", id="unreported"),
        pytest.param(
            {"finish_reason": "tool_calls"}, "tool_calls", id="provider-tool-calls"
        ),
        pytest.param(
            {"finish_reason": "function_call"},
            "tool_calls",
            id="provider-function-call",
        ),
        pytest.param(
            {"finish_reason": "max_tokens"}, "stop", id="unknown-provider-reason"
        ),
    ],
)
async def test_chat_finish_reason_matches_the_provider(
    metadata: dict[str, str],
    expected: str,
) -> None:
    app = _app_returning(AIMessage(content="answer", response_metadata=metadata))

    async with _client(app) as client:
        completion = await client.chat.completions.create(
            model="test",
            messages=[{"role": "user", "content": "Hi"}],
        )
        stream = await client.chat.completions.create(
            model="test",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        reported = [
            chunk.choices[0].finish_reason
            async for chunk in stream
            if chunk.choices and chunk.choices[0].finish_reason is not None
        ]

    assert completion.choices[0].finish_reason == expected
    assert reported == [expected]


def _tool_call_message(metadata: dict[str, str] | None = None) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "lookup", "args": {}, "id": "call_lookup"}],
        response_metadata=metadata or {},
    )


async def test_unreported_finish_reason_falls_back_to_tool_calls() -> None:
    app = _app_returning(_tool_call_message())

    async with _client(app) as client:
        completion = await client.chat.completions.create(
            model="test",
            messages=[{"role": "user", "content": "Hi"}],
        )

    assert completion.choices[0].finish_reason == "tool_calls"


async def test_completed_turn_with_tool_calls_reports_tool_calls() -> None:
    app = _app_returning(_tool_call_message({"finish_reason": "stop"}))

    async with _client(app) as client:
        completion = await client.chat.completions.create(
            model="test",
            messages=[{"role": "user", "content": "Hi"}],
        )

    assert completion.choices[0].finish_reason == "tool_calls"


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        pytest.param({"finish_reason": "length"}, "length", id="truncated"),
        pytest.param(
            {"finish_reason": "content_filter"}, "content_filter", id="filtered"
        ),
    ],
)
async def test_provider_limit_wins_over_tool_calls(
    metadata: dict[str, str],
    expected: str,
) -> None:
    app = _app_returning(_tool_call_message(metadata))

    async with _client(app) as client:
        completion = await client.chat.completions.create(
            model="test",
            messages=[{"role": "user", "content": "Hi"}],
        )

    assert completion.choices[0].finish_reason == expected
