"""Tests for the ``project`` v1 operations."""

from pathlib import Path

import pytest

from rayforge.core.api.builtin.project.v1.params import SaveProjectParams
from rayforge.core.api.builtin.project.v1.results import SaveResult


@pytest.mark.asyncio
async def test_save_writes_a_ryp_file(
    api_registry, api_context, editor, tmp_path
):
    target = tmp_path / "project"

    result = await api_registry.call(
        "project",
        1,
        "save",
        SaveProjectParams(path=str(target)),
        api_context,
    )

    assert isinstance(result, SaveResult)
    assert isinstance(result.path, Path)
    assert result.path.suffix == ".ryp"
    assert result.path.is_file()
    assert editor.is_saved


@pytest.mark.asyncio
async def test_save_keeps_an_existing_suffix(
    api_registry, api_context, tmp_path
):
    target = tmp_path / "project.ryp"

    result = await api_registry.call(
        "project",
        1,
        "save",
        SaveProjectParams(path=str(target)),
        api_context,
    )

    assert result.path == target


@pytest.mark.asyncio
async def test_save_appends_ryp_to_a_foreign_suffix(
    api_registry, api_context, tmp_path
):
    target = tmp_path / "project.v2"

    result = await api_registry.call(
        "project",
        1,
        "save",
        SaveProjectParams(path=str(target)),
        api_context,
    )

    assert result.path == tmp_path / "project.v2.ryp"
