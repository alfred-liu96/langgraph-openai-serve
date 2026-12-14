from typing import cast

import pytest
from openai import AsyncOpenAI
from pydantic import JsonValue, ValidationError

from langgraph_openai_serve import GraphConfig, GraphRegistry
from langgraph_openai_serve.api.models.schemas import Model
from langgraph_openai_serve.protocol import MODEL_OBJECT_FIELDS
from tests.graph.support.message import make_message_graph


async def test_models_advertise_attributes_as_top_level_fields(
    openai_client: AsyncOpenAI,
    graph_registry: GraphRegistry,
) -> None:
    graph_registry.graphs["test"] = GraphConfig(
        graph=make_message_graph(),
        description="DUMMY",
        attributes={"model_type": "vlm", "max_model_len": 1048576},
    )

    retrieved = (await openai_client.models.retrieve("test")).model_extra or {}
    listed = (await openai_client.models.list()).data[0].model_extra or {}

    # The OpenAI SDK keeps the fields a model object does not declare in extras,
    # and both routes advertise them.
    assert (retrieved["model_type"], retrieved["max_model_len"]) == ("vlm", 1048576)
    assert (listed["model_type"], listed["max_model_len"]) == ("vlm", 1048576)


async def test_models_omit_attributes_that_are_not_configured(
    openai_client: AsyncOpenAI,
) -> None:
    retrieved = (await openai_client.models.retrieve("test")).model_extra or {}
    listed = (await openai_client.models.list()).data[0].model_extra or {}

    # An unconfigured model keeps the standard fields and the extension only.
    assert set(retrieved) == {"lgos"}
    assert set(listed) == {"lgos"}


@pytest.mark.parametrize("reserved", sorted(MODEL_OBJECT_FIELDS))
def test_registration_rejects_attributes_that_overwrite_model_fields(
    reserved: str,
) -> None:
    with pytest.raises(ValidationError):
        GraphConfig(
            graph=make_message_graph(),
            description="DUMMY",
            attributes={reserved: "overwritten"},
        )


def test_model_object_fields_cover_every_declared_model_field() -> None:
    # A field added to the model object must become a reserved attribute key.
    assert frozenset(Model.model_fields) == MODEL_OBJECT_FIELDS


async def test_attributes_edited_after_registration_cannot_change_model_identity(
    openai_client: AsyncOpenAI,
    graph_registry: GraphRegistry,
) -> None:
    graph_config = GraphConfig(
        graph=make_message_graph(),
        description="DUMMY",
        attributes={"model_type": "vlm"},
    )
    graph_registry.graphs["test"] = graph_config
    # The mapping is mutable after registration, so publication must keep the
    # model's own fields authoritative rather than let an attribute rename it.
    cast("dict[str, JsonValue]", graph_config.attributes)["id"] = "hijacked"

    model = await openai_client.models.retrieve("test")

    assert model.id == "test"
    assert (model.model_extra or {})["model_type"] == "vlm"


@pytest.mark.parametrize("value", [object(), float("nan"), float("inf")])
def test_registration_rejects_attributes_that_are_not_json(value: object) -> None:
    # Non-finite numbers are floats but not JSON, and an attribute is published as
    # an undeclared model field, so nothing downstream validates it again.
    with pytest.raises(ValidationError):
        GraphConfig.model_validate(
            {
                "graph": make_message_graph(),
                "description": "DUMMY",
                "attributes": {"max_len": value},
            }
        )
