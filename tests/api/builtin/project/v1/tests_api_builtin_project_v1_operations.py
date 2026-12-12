"""Tests for the ``project`` v1 operations."""

from pathlib import Path

import pytest


@pytest.mark.asyncio
async def test_save_writes_a_ryp_file(
    api_registry, api_context, editor, tmp_path
):
    target = tmp_path / "project"

    result = await api_registry.call(
        "project", 1, "save", {"path": str(target)}, api_context
    )

    assert result["path"].endswith(".ryp")
    assert Path(result["path"]).is_file()
    assert editor.is_saved


@pytest.mark.asyncio
async def test_save_keeps_an_existing_suffix(
    api_registry, api_context, tmp_path
):
    target = tmp_path / "project.ryp"

    result = await api_registry.call(
        "project", 1, "save", {"path": str(target)}, api_context
    )

    assert result["path"] == str(target)
