# Model Attributes

A registered graph can advertise free-form attributes as top-level fields of its
model object, next to `id`, `created`, and the `lgos` extension. Clients read
them to decide which model fits a request, for example its input budget or a
cost hint.

```mermaid
flowchart LR
    A[GraphConfig.attributes] --> B[Top-level model fields]
    B --> C[GET /v1/models]
    B --> D[GET /v1/models/{model}]
```

## Advertise Attributes

Pass a JSON object as `GraphConfig.attributes`. Values must be JSON, so nested
objects and arrays are allowed, and keys are yours to choose apart from the
model's own fields and the names the `lgos` extension already uses.

```python
from langgraph_openai_serve import GraphConfig

graph_config = GraphConfig(
    graph=build_graph,
    description="Answer questions over the support handbook.",
    attributes={"model_type": "vlm", "max_model_len": 1048576, "tags": ["rag"]},
)
```

Both model routes publish each attribute as a sibling of the standard fields:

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
    "client_tools": []
  },
  "model_type": "vlm",
  "max_model_len": 1048576,
  "tags": ["rag"]
}
```

!!! note
    A graph that registers no attributes publishes none, so an existing model's
    payload does not change. LGOS validates that the values are JSON and attaches
    no meaning to any key; each value is advertised exactly as registered.

!!! warning "Reserved keys"
    `id`, `object`, `created`, `owned_by`, and `lgos` are the model object's own
    fields, so registration fails when an attribute uses one of them. The
    alternative, letting an attribute overwrite them, would change what
    identifies the model instead of describing it. Publication also drops those
    keys, so a mapping edited after registration still cannot rename the model.

!!! warning "Do not mirror the `lgos` extension"
    `description`, `features`, `server_tools`, `client_tools`, and
    `client_settings` are not reserved, so an attribute may use them, but the
    result is two values for one concept: a top-level `description` beside
    `lgos.description`, and a client that reads the top-level one gets the
    attribute. LGOS does not arbitrate between them. Advertise what the
    extension does not already describe, such as `model_type` or
    `max_model_len`.

!!! note "Why `GraphConfig` names it `attributes`"
    OpenAI already uses `metadata` for the request-level key-value bag, and
    upstream calls the whole `lgos` extension "model metadata", so a field named
    `metadata` would collide with both. The registered field is `attributes`;
    the keys inside it are yours to choose.

!!! note "Why the model accepts undeclared fields"
    Upstream declares these five fields and rejects any other, so this fork
    relaxes the model object to accept the attributes it advertises. That is the
    one upstream contract this feature changes, and it is why the fork keeps the
    rest of the extension untouched. The relaxation reaches generated clients
    too: the model object in the OpenAPI document gains
    `additionalProperties: true`.

!!! warning "Upstream contract"
    [OpenAI API Compatibility](../explanation/openai-compatibility.md) is an
    upstream document, and it says LGOS keeps the model object's standard fields
    unchanged and advertises discovery inside the `lgos` extension. Attributes
    narrow that claim for this fork: the extension keeps exactly its documented
    fields, and attributes sit beside it at the top level. Read the two documents
    together.

!!! note
    `GraphConfig` is frozen, so `attributes` cannot be reassigned after
    registration, but the mapping itself is mutable, including nested values.
    Pass it to the constructor instead of editing a registered graph's mapping in
    place.

## Read Attributes

The OpenAI SDK keeps fields a model object does not declare in `model_extra`, so
a client reads an attribute from there:

```python
model = await client.models.retrieve("support-rag")
print(model.model_extra["max_model_len"])
```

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
