"""Protocol-neutral inputs exposed to graph adapters."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypeAlias

from pydantic import JsonValue


@dataclass(frozen=True, slots=True)
class ClientFunctionTool:
    """A client-supplied function available to the graph."""

    name: str
    description: str | None
    parameters: Mapping[str, JsonValue] | None
    strict: bool | None


@dataclass(frozen=True, slots=True)
class NamedFunctionToolChoice:
    """Require one named function."""

    name: str


@dataclass(frozen=True, slots=True)
class NamedCustomToolChoice:
    """Require one named custom tool."""

    name: str


ClientToolChoice: TypeAlias = (
    Literal["none", "auto", "required"]
    | NamedFunctionToolChoice
    | NamedCustomToolChoice
)
"""A normalized ``tool_choice``: a mode, or one named tool the model must call."""


@dataclass(frozen=True, slots=True)
class JsonSchemaResponseFormat:
    """A caller-supplied JSON Schema that constrains the model's output."""

    name: str
    schema: Mapping[str, JsonValue]
    strict: bool | None = None
    description: str | None = None


@dataclass(frozen=True, slots=True)
class ResponseFormat:
    """A normalized output format: text, JSON object, or JSON schema."""

    type: Literal["text", "json_object", "json_schema"]
    json_schema: JsonSchemaResponseFormat | None = None


@dataclass(frozen=True, slots=True)
class GraphRequest:
    """Request data shared by protocol decoders and graph execution."""

    model: str
    metadata: Mapping[str, str]
    # The end user: `safety_identifier`, or OpenAI's deprecated `user` field.
    user: str | None
    tools: tuple[ClientFunctionTool, ...]
    tool_choice: ClientToolChoice | None
    parallel_tool_calls: bool | None
    server_tools: tuple[str, ...] = ()
    # LGOS exposes these generation controls without acting on them: a graph
    # applies whichever ones its own model configuration supports.
    response_format: ResponseFormat | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
