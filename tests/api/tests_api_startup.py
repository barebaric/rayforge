"""Tests that the API registry is wired into application startup."""

import pytest

from rayforge.core.api import api_registry
from rayforge.core.registration import REGISTRY_TABLE


def test_the_registry_is_cleaned_up_with_addons():
    entry = next(
        item for item in REGISTRY_TABLE if item.param_name == "api_registry"
    )

    assert entry.hook_name is None
    assert entry.worker_ok is False


@pytest.mark.asyncio
async def test_builtin_apis_are_registered_when_addons_load(
    context_initializer,
):
    assert api_registry.get("document", 1) is not None
    assert api_registry.get("workflow", 1) is not None
    assert api_registry.get("step", 1) is not None
    assert api_registry.get("recipe", 1) is not None
    assert api_registry.get("canvas", 1) is not None
    assert api_registry.get("project", 1) is not None
    assert api_registry.get("history", 1) is not None
