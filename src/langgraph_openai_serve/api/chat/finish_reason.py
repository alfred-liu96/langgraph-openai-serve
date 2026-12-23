"""Report the final provider finish reason as a Chat Completions value."""

from typing import Literal, TypeAlias

from langchain_core.messages import AIMessage

ChatFinishReason: TypeAlias = Literal[
    "stop",
    "length",
    "tool_calls",
    "content_filter",
]
"""The Chat Completions ``finish_reason`` values LGOS can report."""

_PROVIDER_REASONS: dict[str, ChatFinishReason] = {
    "stop": "stop",
    "length": "length",
    "content_filter": "content_filter",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
}


def chat_finish_reason(message: AIMessage, *, has_tool_calls: bool) -> ChatFinishReason:
    """
    Map the final provider outcome, falling back to the graph's tool calls.

    An agent loop makes several model calls and the final ``AIMessage`` carries
    the last turn's metadata, which is where a truncation of the answer appears.
    ``length`` and ``content_filter`` win over tool calls so a client can tell a
    truncated answer from an invalid one.
    """
    reported = _PROVIDER_REASONS.get(
        str(message.response_metadata.get("finish_reason"))
    )
    if reported in {"length", "content_filter"}:
        return reported
    if has_tool_calls or reported == "tool_calls":
        return "tool_calls"
    return "stop"
