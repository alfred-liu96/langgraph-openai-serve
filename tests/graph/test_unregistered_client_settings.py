"""Reserved settings for graphs that declare no public settings."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import pytest
from fastapi import FastAPI
from httpx2 import ASGITransport, AsyncClient
from openai import AsyncOpenAI, BadRequestError

from langgraph_openai_serve import (
    ClientSettings,
    GraphConfig,
    GraphFeature,
    GraphRegistry,
    GraphRequest,
    InMemoryBackgroundBackend,
    LanggraphOpenaiServe,
)
from langgraph_openai_serve.core.errors import InvalidRequestError
from langgraph_openai_serve.protocol import SETTINGS_METADATA_KEY
from tests.graph.support.message import make_message_graph


class PublicSettings(ClientSettings):
    enabled: bool = True


def make_request(metadata: dict[str, str]) -> GraphRequest:
    return GraphRequest(
        model="test",
        metadata=metadata,
        user=None,
        tools=(),
        tool_choice=None,
        parallel_tool_calls=None,
    )


async def test_unregistered_settings_are_rejected() -> None:
    graph = make_message_graph()
    graph_config = GraphConfig(graph=graph, description="DUMMY")

    with pytest.raises(InvalidRequestError) as exc_info:
        await graph_config.build_context(
            make_request({SETTINGS_METADATA_KEY: '{"enabled":false}'}),
            graph,
        )

    assert exc_info.value.param == f"metadata.{SETTINGS_METADATA_KEY}"


async def test_requests_without_settings_build_no_context() -> None:
    graph = make_message_graph()
    graph_config = GraphConfig(graph=graph, description="DUMMY")

    assert await graph_config.build_context(make_request({}), graph) is None


async def test_declared_settings_are_still_validated() -> None:
    graph = make_message_graph(context_schema=PublicSettings)
    graph_config = GraphConfig(
        graph=graph,
        description="DUMMY",
        client_settings=PublicSettings,
    )

    context = await graph_config.build_context(
        make_request({SETTINGS_METADATA_KEY: '{"enabled":false}'}),
        graph,
    )

    assert context == PublicSettings(enabled=False)


async def test_a_context_factory_still_reads_other_metadata() -> None:
    graph = make_message_graph(context_schema=PublicSettings)
    received: dict[str, object] = {}

    def context_factory(request, settings):
        received["conversation_id"] = request.metadata.get("conversation_id")
        received["settings"] = settings
        return PublicSettings()

    graph_config = GraphConfig(
        graph=graph,
        description="DUMMY",
        context_factory=context_factory,
    )

    await graph_config.build_context(make_request({"conversation_id": "c-1"}), graph)

    assert received == {"conversation_id": "c-1", "settings": None}

    with pytest.raises(InvalidRequestError) as exc_info:
        await graph_config.build_context(
            make_request({SETTINGS_METADATA_KEY: '{"enabled":false}'}),
            graph,
        )

    assert exc_info.value.param == f"metadata.{SETTINGS_METADATA_KEY}"


async def test_the_http_layer_rejects_unregistered_settings(
    openai_client: AsyncOpenAI,
) -> None:
    with pytest.raises(BadRequestError) as error:
        await openai_client.responses.create(
            model="test",
            input="Hello",
            store=False,
            metadata={SETTINGS_METADATA_KEY: '{"enabled":false}'},
        )

    assert error.value.param == f"metadata.{SETTINGS_METADATA_KEY}"


async def test_the_chat_layer_rejects_unregistered_settings(
    openai_client: AsyncOpenAI,
) -> None:
    with pytest.raises(BadRequestError) as error:
        await openai_client.chat.completions.create(
            model="test",
            messages=[{"role": "user", "content": "Hello"}],
            metadata={SETTINGS_METADATA_KEY: '{"enabled":false}'},
        )

    assert error.value.param == f"metadata.{SETTINGS_METADATA_KEY}"


@asynccontextmanager
async def _background_client(
    registry: GraphRegistry,
) -> AsyncGenerator[AsyncOpenAI, None]:
    backend = InMemoryBackgroundBackend(registry)
    app = FastAPI(lifespan=backend.lifespan)
    LanggraphOpenaiServe(
        registry=registry,
        app=app,
        background=backend,
    ).bind_openai_api()
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http,
        AsyncOpenAI(
            api_key="test",
            base_url="http://test/v1",
            http_client=http,
            max_retries=0,
        ) as client,
    ):
        yield client


async def test_a_background_request_rejects_unregistered_settings() -> None:
    registry = GraphRegistry(
        graphs={
            "test": GraphConfig(
                graph=make_message_graph(),
                description="DUMMY",
                features=frozenset({GraphFeature.BACKGROUND}),
            )
        }
    )

    async with _background_client(registry) as client:
        with pytest.raises(BadRequestError) as error:
            await client.responses.create(
                model="test",
                input="Hello",
                background=True,
                metadata={SETTINGS_METADATA_KEY: '{"enabled":false}'},
            )

    assert error.value.param == f"metadata.{SETTINGS_METADATA_KEY}"
