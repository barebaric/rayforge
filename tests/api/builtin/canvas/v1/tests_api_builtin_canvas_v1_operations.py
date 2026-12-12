"""Tests for the ``canvas`` v1 operations."""

import pytest

from rayforge.core.api import ApiContext, ApiContextError
from rayforge.core.api.builtin.canvas.v1.results import PreviewResult


@pytest.mark.asyncio
async def test_preview_returns_the_png_and_settled(api_registry, api_context):
    result = await api_registry.call("canvas", 1, "preview", None, api_context)

    assert isinstance(result, PreviewResult)
    assert result.png == b"png"
    assert result.settled is True


@pytest.mark.asyncio
async def test_preview_requires_a_snapshot_service(api_registry, editor):
    context = ApiContext(
        {
            "editor": editor,
            "run_on_main": lambda func, *args: func(*args),
        }
    )

    with pytest.raises(ApiContextError, match="snapshot"):
        await api_registry.call("canvas", 1, "preview", None, context)
