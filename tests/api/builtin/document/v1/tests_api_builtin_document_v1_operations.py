"""Tests for the ``document`` v1 operations."""

from pathlib import Path

import pytest

from rayforge.core.group import Group
from rayforge.core.workpiece import WorkPiece

ASSET_DIR = Path(__file__).resolve().parents[4] / "doceditor" / "assets"


@pytest.mark.asyncio
async def test_get_reports_workflows_and_items(
    api_registry, api_context, editor
):
    part = WorkPiece(name="Square")
    editor.doc.add_child(part)

    document = await api_registry.call("document", 1, "get", {}, api_context)

    assert [item["uid"] for item in document["items"]] == [part.uid]
    assert document["items"][0]["name"] == "Square"
    assert document["workflows"][0]["uid"] == editor.doc.workflows[0].uid
    assert document["machine"] is not None


@pytest.mark.asyncio
async def test_get_reports_group_bounds(api_registry, api_context, editor):
    part = WorkPiece(name="Part")
    part.pos = (10.0, 20.0)
    group = Group(name="Group")
    group.add_child(part)
    editor.doc.add_child(group)

    document = await api_registry.call("document", 1, "get", {}, api_context)

    group_info = document["items"][0]
    child_info = group_info["children"][0]
    for key in ("x", "y", "width", "height"):
        assert group_info[key] == pytest.approx(child_info[key])


@pytest.mark.asyncio
async def test_transform_moves_and_resizes(api_registry, api_context, editor):
    part = WorkPiece(name="Square")
    editor.doc.add_child(part)

    result = await api_registry.call(
        "document",
        1,
        "transform_items",
        {
            "uids": [part.uid],
            "x": 25.0,
            "y": 30.0,
            "width": 40.0,
            "height": 20.0,
        },
        api_context,
    )

    assert result[0]["x"] == pytest.approx(25.0, abs=1e-3)
    assert result[0]["y"] == pytest.approx(30.0, abs=1e-3)
    assert result[0]["width"] == pytest.approx(40.0, abs=1e-3)
    assert result[0]["height"] == pytest.approx(20.0, abs=1e-3)


@pytest.mark.asyncio
async def test_transform_requires_something_to_change(
    api_registry, api_context, editor
):
    part = WorkPiece(name="Square")
    editor.doc.add_child(part)

    with pytest.raises(ValueError, match="Nothing to change"):
        await api_registry.call(
            "document",
            1,
            "transform_items",
            {"uids": [part.uid]},
            api_context,
        )


@pytest.mark.asyncio
async def test_transform_rejects_a_non_positive_size(
    api_registry, api_context, editor
):
    part = WorkPiece(name="Square")
    editor.doc.add_child(part)

    with pytest.raises(ValueError, match="greater than zero"):
        await api_registry.call(
            "document",
            1,
            "transform_items",
            {"uids": [part.uid], "width": 0},
            api_context,
        )


@pytest.mark.asyncio
async def test_delete_is_undoable(api_registry, api_context, editor):
    part = WorkPiece(name="Square")
    editor.doc.add_child(part)

    deleted = await api_registry.call(
        "document", 1, "delete_items", {"uids": [part.uid]}, api_context
    )

    assert deleted["deleted"] == [part.uid]
    assert part not in editor.doc.content_items

    await api_registry.call("history", 1, "undo", {}, api_context)
    assert part in editor.doc.content_items


@pytest.mark.asyncio
async def test_import_file_adds_parts_to_a_workflow(
    api_registry, api_context, editor
):
    workflow = editor.doc.workflows[0]
    path = ASSET_DIR / "10x10_square.svg"

    imported = await api_registry.call(
        "document",
        1,
        "import_file",
        {
            "path": str(path),
            "mode": "vector",
            "workflow_uid": workflow.uid,
        },
        api_context,
    )

    assert imported
    uids = {item.uid for item in editor.doc.content_items}
    assert {item["uid"] for item in imported} <= uids
    assert workflow.steps
