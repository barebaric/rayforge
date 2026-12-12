"""Tests for the ``history`` v1 operations."""

import pytest

from rayforge.core.workpiece import WorkPiece


@pytest.mark.asyncio
async def test_undo_and_redo_report_when_there_is_nothing_to_do(
    api_registry, api_context
):
    assert await api_registry.call("history", 1, "undo", {}, api_context) == {
        "done": False
    }
    assert await api_registry.call("history", 1, "redo", {}, api_context) == {
        "done": False
    }


@pytest.mark.asyncio
async def test_undo_and_redo_move_through_the_history(
    api_registry, api_context, editor
):
    part = WorkPiece(name="Square")
    editor.doc.add_child(part)
    await api_registry.call(
        "document",
        1,
        "transform_items",
        {"uids": [part.uid], "x": 20.0, "y": 10.0},
        api_context,
    )
    assert part.pos == pytest.approx((20.0, 10.0))

    assert await api_registry.call("history", 1, "undo", {}, api_context) == {
        "done": True
    }
    assert part.pos == pytest.approx((0.0, 0.0))

    assert await api_registry.call("history", 1, "redo", {}, api_context) == {
        "done": True
    }
    assert part.pos == pytest.approx((20.0, 10.0))
