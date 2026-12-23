"""Request models for the supported Chat Completions subset."""

from enum import StrEnum
from typing import Annotated, Literal, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationInfo,
    field_validator,
    model_validator,
)

from langgraph_openai_serve.api.chat.structured_output import ChatResponseFormat
from langgraph_openai_serve.api.metadata import (
    OPENAI_METADATA_MAX_PAIRS,
    MetadataKey,
    MetadataValue,
    SafetyIdentifier,
)


class _ChatRequestModel(BaseModel):
    """Reject fields outside the supported Chat Completions subset."""

    model_config = ConfigDict(extra="forbid")


class Role(StrEnum):
    """Role options for chat messages."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ToolCallFunction(_ChatRequestModel):
    """Model for a tool call function."""

    name: str
    arguments: str


class ToolCall(_ChatRequestModel):
    """Model for a tool call."""

    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatCompletionTextContentPart(_ChatRequestModel):
    """One text part in a Chat Completions message."""

    type: Literal["text"]
    text: str


class ChatCompletionFileReference(_ChatRequestModel):
    """One uploaded file, referenced by its Files API ID or inlined as base64."""

    file_id: str | None = None
    # Declared before ``file_data`` so its validator can see the name.
    filename: str | None = None
    file_data: str | None = None
    # Declared MIME types are passed through; the graph decides how to read them.
    content_type: str | None = None
    mime_type: str | None = None

    @field_validator("file_data")
    @classmethod
    def _inline_source(cls, value: str | None, info: ValidationInfo) -> str | None:
        """Keep an inline file self-describing and unambiguous."""
        if value is None:
            return value
        if info.data.get("file_id") is not None:
            msg = "Provide exactly one of file_id or file_data."
            raise ValueError(msg)
        if not info.data.get("filename"):
            msg = "filename is required with file_data."
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _one_source(self) -> "ChatCompletionFileReference":
        """Reject a file reference that selects no file content."""
        if self.file_id is None and self.file_data is None:
            msg = "file.file_id or file.file_data is required"
            raise ValueError(msg)
        return self


class ChatCompletionFileContentPart(_ChatRequestModel):
    """One native Chat Completions file content part."""

    type: Literal["file"]
    file: ChatCompletionFileReference


class ChatCompletionImageURL(_ChatRequestModel):
    """An image's URL, which may be a base64 data URL."""

    url: Annotated[str, Field(min_length=1)]
    detail: Literal["auto", "low", "high", "original"] = "auto"


class ChatCompletionImageContentPart(_ChatRequestModel):
    """One native Chat Completions image content part."""

    type: Literal["image_url"]
    image_url: ChatCompletionImageURL


ChatCompletionContentPart: TypeAlias = Annotated[
    ChatCompletionTextContentPart
    | ChatCompletionFileContentPart
    | ChatCompletionImageContentPart,
    Field(discriminator="type"),
]
ChatCompletionMessageContent: TypeAlias = list[ChatCompletionContentPart] | str


class ChatCompletionRequestMessage(_ChatRequestModel):
    """Model for a chat completion request message."""

    role: Role
    content: ChatCompletionMessageContent | None = None
    name: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    # SDK assistant messages serialize these nulls even when LGOS does not
    # implement the corresponding output modality or deprecated function call.
    refusal: None = None
    annotations: None = None
    audio: None = None
    function_call: None = None


class FunctionDefinition(_ChatRequestModel):
    """Model for a function definition."""

    name: str
    description: str | None = None
    parameters: dict[str, JsonValue] | None = None
    strict: bool | None = None


class Tool(_ChatRequestModel):
    """Model for a tool."""

    type: Literal["function"] = "function"
    function: FunctionDefinition


class NamedToolChoiceFunction(_ChatRequestModel):
    """Function selected by a named Chat Completions tool choice."""

    name: str


class NamedToolChoice(_ChatRequestModel):
    """Named function tool choice accepted by Chat Completions."""

    type: Literal["function"] = "function"
    function: NamedToolChoiceFunction


ChatToolChoice = NamedToolChoice | Literal["none", "auto", "required"]


class ChatCompletionRequest(_ChatRequestModel):
    """Model for a chat completion request."""

    model: str
    messages: list[ChatCompletionRequestMessage] = Field(min_length=1)
    stream: bool | None = False
    stream_options: "ChatCompletionStreamOptions | None" = None
    # OpenAI's end-user field; it replaces the deprecated `user`.
    safety_identifier: SafetyIdentifier | None = None
    user: str | None = None
    tools: list[Tool] | None = None
    tool_choice: ChatToolChoice | None = None
    parallel_tool_calls: bool | None = None
    metadata: dict[MetadataKey, MetadataValue] | None = Field(
        default=None,
        max_length=OPENAI_METADATA_MAX_PAIRS,
    )
    # LGOS passes these generation controls to the graph without applying them.
    response_format: ChatResponseFormat | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None

    @model_validator(mode="after")
    def validate_stream_options(self) -> "ChatCompletionRequest":
        """Allow stream options only for streaming requests."""
        if self.stream_options is not None and not self.stream:
            msg = "stream_options may only be set when stream is true"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_max_tokens(self) -> "ChatCompletionRequest":
        """Reject two output limits that would silently override each other."""
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            msg = "Provide only one of max_tokens or max_completion_tokens."
            raise ValueError(msg)
        return self


class ChatCompletionStreamOptions(_ChatRequestModel):
    """Options that affect Chat Completions streaming."""

    include_usage: bool | None = False
