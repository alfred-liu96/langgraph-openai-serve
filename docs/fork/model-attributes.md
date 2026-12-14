# Model Attributes

A registered graph can advertise free-form attributes next to its description,
features, and tools. Clients read them to decide which model fits a request, for
example its input budget or a cost hint.

```mermaid
flowchart LR
    A[GraphConfig.attributes] --> B[lgos.attributes]
    B --> C[GET /v1/models]
    B --> D[GET /v1/models/{model}]
```

## Advertise Attributes

Pass a JSON object as `GraphConfig.attributes`. Values must be JSON, so nested
objects and arrays are allowed, and keys are yours to choose.

```python
from langgraph_openai_serve import GraphConfig

graph_config = GraphConfig(
    graph=build_graph,
    description="Answer questions over the support handbook.",
    attributes={"max_len": 8192, "cost_per_1k": 0.002, "tags": ["rag"]},
)
```

Both model routes publish it under the `lgos` extension:

```json
{
  "id": "support-rag",
  "object": "model",
  "created": 1743771509,
  "owned_by": "langgraph-openai-serve",
  "lgos": {
    "description": "Answer questions over the support handbook.",
    "features": [],
    "server_tools": [],
    "client_tools": [],
    "attributes": {"max_len": 8192, "cost_per_1k": 0.002, "tags": ["rag"]}
  }
}
```

!!! note
    `attributes` is omitted entirely when a graph registers none, so an existing
    model's payload does not change. LGOS validates that the values are JSON and
    advertises them as given; it attaches no meaning to any key.

!!! warning "Fork extension"
    `lgos.attributes` is added by this fork and is not part of the upstream
    extension, whose documented fields stop at `description`, `features`,
    `server_tools`, and `client_tools`. Upstream treats added extension fields
    as backward-compatible, so a client that does not know this field can ignore
    it, and a client that does rely on it should read its absence as "no
    attributes" rather than as a broken endpoint.

!!! note "Why not `metadata`"
    Upstream calls the whole `lgos` extension "model metadata", and OpenAI
    already uses `metadata` for the request-level key-value bag. A field named
    `metadata` inside the `lgos` extension would collide with both, so this fork
    uses `attributes`. Keep the name: it is what keeps this addition mergeable
    with upstream.

!!! note
    `GraphConfig` is frozen, so `attributes` cannot be reassigned after
    registration, but the mapping itself is mutable, including nested values.
    Pass it to the constructor instead of editing a registered graph's mapping in
    place.

## Enforce A Limit

Advertising a limit does not enforce it. To reject a request that exceeds it,
check the limit in the graph's own adapter, where `InvalidRequestError` becomes
a standard OpenAI error response:

```python
from typing import Any

from langchain_core.messages import BaseMessage

from langgraph_openai_serve import GraphConfig, GraphRequest, InvalidRequestError

MAX_MESSAGES = 8192


def to_input(request: GraphRequest, messages: list[BaseMessage]) -> Any:
    if len(messages) > MAX_MESSAGES:
        raise InvalidRequestError(
            f"This model accepts at most {MAX_MESSAGES} messages.",
            param="input",
            code="context_length_exceeded",
        )
    return {"messages": messages}


graph_config = GraphConfig(
    graph=build_graph,
    description="Answer questions over the support handbook.",
    attributes={"max_messages": MAX_MESSAGES},
    request_to_input=to_input,
)
```
