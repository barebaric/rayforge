"""Tests for the ``canvas`` v1 operations."""

import base64

import pytest

from rayforge.core.api import ApiContext, ApiContextError


@pytest.mark.asyncio
async def test_preview_returns_base64_and_settled(api_registry, api_context):
    result = await api_registry.call("canvas", 1, "preview", {}, api_context)

    assert base64.b64decode(result["png_base64"]) == b"png"
    assert result["settled"] is True


@pytest.mark.asyncio
async def test_preview_requires_a_snapshot_service(api_registry, editor):
    context = ApiContext(
        {
            "editor": editor,
            "run_on_main": lambda func, *args: func(*args),
        }
    )

    with pytest.raises(ApiContextError, match="snapshot"):
        await api_registry.call("canvas", 1, "preview", {}, context)
