"""Chat request fields LGOS accepts and hands to a graph unchanged."""

import pytest
from openai import AsyncOpenAI, BadRequestError
from pydantic import JsonValue

from langgraph_openai_serve import GraphRegistry
from langgraph_openai_serve.graph.request import (
    JsonSchemaResponseFormat,
    ResponseFormat,
)
from tests.graph.support.registration import capture_graph_inputs

# A pydantic-generated schema: $defs, anyOf for optional fields, and neither
# additionalProperties: false nor a complete required list. Enforcing OpenAI's
# strict mode would reject it, so LGOS only checks its shape.
FOOTPRINT_SCHEMA: dict[str, JsonValue] = {
    "$defs": {
        "Dimension": {
            "properties": {"value": {"type": "number"}},
            "required": ["value"],
            "type": "object",
        }
    },
    "properties": {
        "package": {"type": "string"},
        "dimension": {"anyOf": [{"$ref": "#/$defs/Dimension"}, {"type": "null"}]},
    },
    "required": ["package"],
    "title": "Footprint",
    "type": "object",
}

MAX_OUTPUT_TOKENS = 512


async def test_structured_output_format_reaches_the_graph(
    openai_client: AsyncOpenAI,
    graph_registry: GraphRegistry,
) -> None:
    inputs = capture_graph_inputs(graph_registry)

    response = await openai_client.chat.completions.create(
        model="test",
        messages=[{"role": "user", "content": "Hi"}],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "footprint",
                "schema": FOOTPRINT_SCHEMA,
                "strict": False,
            },
        },
    )

    assert response.choices[0].finish_reason == "stop"
    assert inputs.requests[0].response_format == ResponseFormat(
        type="json_schema",
        json_schema=JsonSchemaResponseFormat(
            name="footprint",
            schema=FOOTPRINT_SCHEMA,
            strict=False,
            description=None,
        ),
    )


@pytest.mark.parametrize("format_type", ["text", "json_object"])
async def test_plain_output_formats_reach_the_graph(
    openai_client: AsyncOpenAI,
    graph_registry: GraphRegistry,
    format_type: str,
) -> None:
    inputs = capture_graph_inputs(graph_registry)

    await openai_client.chat.completions.create(
        model="test",
        messages=[{"role": "user", "content": "Hi"}],
        response_format={"type": format_type},
    )

    response_format = inputs.requests[0].response_format
    assert response_format is not None
    assert (response_format.type, response_format.json_schema) == (format_type, None)


async def test_unknown_output_format_type_is_rejected(
    openai_client: AsyncOpenAI,
) -> None:
    with pytest.raises(BadRequestError) as exc_info:
        await openai_client.post(
            "/chat/completions",
            cast_to=object,
            body={
                "model": "test",
                "messages": [{"role": "user", "content": "Hi"}],
                "response_format": {"type": "yaml"},
            },
        )

    error = exc_info.value.response.json()["error"]
    assert (error["type"], error["param"]) == (
        "invalid_request_error",
        "response_format.type",
    )


async def test_json_schema_format_requires_a_schema(
    openai_client: AsyncOpenAI,
) -> None:
    with pytest.raises(BadRequestError) as exc_info:
        await openai_client.post(
            "/chat/completions",
            cast_to=object,
            body={
                "model": "test",
                "messages": [{"role": "user", "content": "Hi"}],
                "response_format": {"type": "json_schema"},
            },
        )

    error = exc_info.value.response.json()["error"]
    assert (error["type"], error["param"]) == (
        "invalid_request_error",
        "response_format",
    )
    assert "json_schema" in error["message"]


async def test_generation_controls_reach_the_graph(
    openai_client: AsyncOpenAI,
    graph_registry: GraphRegistry,
) -> None:
    inputs = capture_graph_inputs(graph_registry)

    await openai_client.chat.completions.create(
        model="test",
        messages=[{"role": "user", "content": "Hi"}],
        max_completion_tokens=8192,
        temperature=0.25,
        top_p=0.9,
        seed=42,
    )

    request = inputs.requests[0]
    assert (request.max_tokens, request.temperature, request.top_p, request.seed) == (
        8192,
        0.25,
        0.9,
        42,
    )


async def test_max_tokens_is_accepted_as_the_output_limit(
    openai_client: AsyncOpenAI,
    graph_registry: GraphRegistry,
) -> None:
    inputs = capture_graph_inputs(graph_registry)

    await openai_client.chat.completions.create(
        model="test",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=MAX_OUTPUT_TOKENS,
    )

    assert inputs.requests[0].max_tokens == MAX_OUTPUT_TOKENS


async def test_conflicting_output_limits_are_rejected(
    openai_client: AsyncOpenAI,
) -> None:
    with pytest.raises(BadRequestError) as exc_info:
        await openai_client.chat.completions.create(
            model="test",
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=512,
            max_completion_tokens=1024,
        )

    error = exc_info.value.response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert "max_tokens or max_completion_tokens" in error["message"]


async def test_invalid_output_limit_type_is_rejected(
    openai_client: AsyncOpenAI,
) -> None:
    with pytest.raises(BadRequestError) as exc_info:
        await openai_client.post(
            "/chat/completions",
            cast_to=object,
            body={
                "model": "test",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": "abc",
            },
        )

    error = exc_info.value.response.json()["error"]
    assert (error["type"], error["param"]) == (
        "invalid_request_error",
        "max_tokens",
    )


async def test_file_content_type_reaches_the_graph(
    openai_client: AsyncOpenAI,
    graph_registry: GraphRegistry,
) -> None:
    inputs = capture_graph_inputs(graph_registry)

    await openai_client.chat.completions.create(
        model="test",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read this file."},
                    {
                        "type": "file",
                        "file": {
                            "filename": "datasheet.pdf",
                            "content_type": "application/pdf",
                            "file_data": "AA==",
                        },
                    },
                ],
            }
        ],
    )

    assert inputs.messages[0][0].content == [
        {"type": "text", "text": "Read this file."},
        {
            "type": "file",
            "file": {
                "filename": "datasheet.pdf",
                "file_data": "AA==",
                "content_type": "application/pdf",
            },
        },
    ]
