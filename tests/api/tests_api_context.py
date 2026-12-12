"""Tests for the API context service container."""

from typing import cast

import pytest

from rayforge.core.api import ApiContext, ApiContextError


def test_a_service_can_be_read():
    context = ApiContext({"editor": "the editor"})

    assert context.get("editor") == "the editor"
    assert context.require("editor") == "the editor"
    assert context.has("editor")
    assert not context.has("snapshot")


def test_a_missing_service_raises_a_clear_error():
    context = ApiContext()

    with pytest.raises(ApiContextError, match="'snapshot'"):
        context.require("snapshot")


def test_the_service_mapping_is_read_only():
    services = {"editor": "the editor"}
    context = ApiContext(services)
    services["editor"] = "changed"

    assert context.require("editor") == "the editor"
    with pytest.raises(TypeError):
        cast(dict[str, object], context.services)["editor"] = "changed"
