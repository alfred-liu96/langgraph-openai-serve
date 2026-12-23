"""Decode Chat Completions requests for protocol-neutral graph execution."""

from langchain_core.messages import BaseMessage

from langgraph_openai_serve.api.chat.messages import convert_to_lc_messages
from langgraph_openai_serve.api.chat.schemas import (
    ChatCompletionRequest,
    ChatToolChoice,
)
from langgraph_openai_serve.api.chat.structured_output import ChatResponseFormat
from langgraph_openai_serve.graph.request import (
    ClientFunctionTool,
    ClientToolChoice,
    GraphRequest,
    JsonSchemaResponseFormat,
    NamedFunctionToolChoice,
    ResponseFormat,
)


def decode_chat_request(
    request: ChatCompletionRequest,
) -> tuple[GraphRequest, list[BaseMessage]]:
    """Normalize one Chat Completions request for graph execution."""
    graph_request = GraphRequest(
        model=request.model,
        metadata=dict(request.metadata or {}),
        user=request.safety_identifier or request.user,
        tools=tuple(
            ClientFunctionTool(
                name=tool.function.name,
                description=tool.function.description,
                parameters=(
                    dict(tool.function.parameters)
                    if tool.function.parameters is not None
                    else None
                ),
                strict=tool.function.strict,
            )
            for tool in request.tools or ()
        ),
        tool_choice=_decode_tool_choice(request.tool_choice),
        parallel_tool_calls=request.parallel_tool_calls,
        response_format=_decode_response_format(request.response_format),
        max_tokens=(
            request.max_completion_tokens
            if request.max_completion_tokens is not None
            else request.max_tokens
        ),
        temperature=request.temperature,
        top_p=request.top_p,
        seed=request.seed,
    )
    return (
        graph_request,
        convert_to_lc_messages(request.messages),
    )


def _decode_tool_choice(
    tool_choice: ChatToolChoice | None,
) -> ClientToolChoice | None:
    if tool_choice is None or isinstance(tool_choice, str):
        return tool_choice
    return NamedFunctionToolChoice(name=tool_choice.function.name)


def _decode_response_format(
    response_format: ChatResponseFormat | None,
) -> ResponseFormat | None:
    """Keep the requested output format without interpreting its schema."""
    if response_format is None:
        return None
    schema = response_format.json_schema
    return ResponseFormat(
        type=response_format.type,
        json_schema=None
        if schema is None
        else JsonSchemaResponseFormat(
            name=schema.name,
            schema=dict(schema.schema_),
            strict=schema.strict,
            description=schema.description,
        ),
    )
