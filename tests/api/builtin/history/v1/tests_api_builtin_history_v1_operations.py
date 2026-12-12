"""Tests for the ``history`` v1 operations."""

import pytest

from rayforge.core.api.builtin.document.v1.params import (
    TransformItemsParams,
)
from rayforge.core.api.builtin.history.v1.results import HistoryResult
from rayforge.core.workpiece import WorkPiece


@pytest.mark.asyncio
async def test_undo_and_redo_report_when_there_is_nothing_to_do(
    api_registry, api_context
):
    undo = await api_registry.call("history", 1, "undo", None, api_context)
    redo = await api_registry.call("history", 1, "redo", None, api_context)

    assert isinstance(undo, HistoryResult)
    assert undo.done is False
    assert redo.done is False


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
        TransformItemsParams(uids=(part.uid,), x=20.0, y=10.0),
        api_context,
    )
    assert part.pos == pytest.approx((20.0, 10.0))

    undo = await api_registry.call("history", 1, "undo", None, api_context)
    assert undo.done is True
    assert part.pos == pytest.approx((0.0, 0.0))

    redo = await api_registry.call("history", 1, "redo", None, api_context)
    assert redo.done is True
    assert part.pos == pytest.approx((20.0, 10.0))
