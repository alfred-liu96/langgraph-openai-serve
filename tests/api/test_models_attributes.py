import pytest
from openai import AsyncOpenAI
from pydantic import ValidationError

from langgraph_openai_serve import GraphConfig, GraphRegistry
from tests.graph.support.message import make_message_graph


async def test_models_advertise_configured_attributes(
    openai_client: AsyncOpenAI,
    graph_registry: GraphRegistry,
) -> None:
    graph_registry.graphs["test"] = GraphConfig(
        graph=make_message_graph(),
        description="DUMMY",
        attributes={"max_len": 8192, "tags": ["rag"]},
    )

    retrieved = (await openai_client.models.retrieve("test")).model_extra or {}
    listed = (await openai_client.models.list()).data[0].model_extra or {}

    # Model listing carries the attributes too, so a client can pick a model
    # without a second retrieval.
    assert retrieved["lgos"]["attributes"] == {"max_len": 8192, "tags": ["rag"]}
    assert listed["lgos"]["attributes"] == retrieved["lgos"]["attributes"]


async def test_models_omit_attributes_that_are_not_configured(
    openai_client: AsyncOpenAI,
) -> None:
    retrieved = (await openai_client.models.retrieve("test")).model_extra or {}
    listed = (await openai_client.models.list()).data[0].model_extra or {}

    assert "attributes" not in retrieved["lgos"]
    assert "attributes" not in listed["lgos"]


async def test_registration_rejects_attributes_that_are_not_json() -> None:
    with pytest.raises(ValidationError):
        GraphConfig.model_validate(
            {
                "graph": make_message_graph(),
                "description": "DUMMY",
                "attributes": {"max_len": object()},
            }
        )
