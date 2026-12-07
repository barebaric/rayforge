"""Tests for the dashed outline that marks a hovered part or group."""

from typing import cast
from unittest.mock import MagicMock

import pytest
from raygeo.geo import Matrix

from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.document_tree import DocumentTree
from rayforge.ui_gtk.canvas.canvas import Canvas, SelectionMode
from rayforge.ui_gtk.canvas.element import HoverSource
from rayforge.ui_gtk.canvas.region import ElementRegion
from rayforge.ui_gtk.canvas.shrinkwrap import ShrinkWrapGroup
from rayforge.ui_gtk.canvas2d.elements.workpiece import WorkPieceElement


class _FakeCanvas:
    def __init__(self):
        self.view_transform = Matrix.identity()
        self.edit_context = None
        self.draws = 0

    def queue_draw(self):
        self.draws += 1


def _make_group() -> tuple[ShrinkWrapGroup, _FakeCanvas]:
    canvas = _FakeCanvas()
    group = ShrinkWrapGroup(canvas=canvas)
    return group, canvas


def _make_part() -> tuple[WorkPieceElement, _FakeCanvas]:
    """A part element wired up far enough to draw its hover frame."""
    canvas = _FakeCanvas()
    element = WorkPieceElement.__new__(WorkPieceElement)
    element.canvas = cast(Canvas, canvas)
    element.selected = False
    element.visible = True
    element.hovered = False
    element._hover_sources = set()
    element.parent = None
    element._is_under_interactive_transform = False
    element._world_transform = Matrix.identity()
    element._transform_dirty = False
    return element, canvas


class TestGroupOutlineVisibility:
    def test_outline_is_hidden_while_not_hovered(self):
        group, _canvas = _make_group()
        ctx = MagicMock()

        group.draw(ctx)

        ctx.stroke.assert_not_called()

    def test_outline_is_drawn_while_hovered(self):
        group, _canvas = _make_group()
        group.set_hovered(True, HoverSource.CANVAS)
        ctx = MagicMock()

        group.draw(ctx)

        ctx.stroke.assert_called_once()

    def test_outline_stays_while_any_source_hovers(self):
        group, _canvas = _make_group()
        group.set_hovered(True, HoverSource.CANVAS)
        group.set_hovered(True, HoverSource.EXTERNAL)
        group.set_hovered(False, HoverSource.CANVAS)
        ctx = MagicMock()

        group.draw(ctx)

        ctx.stroke.assert_called_once()

        group.set_hovered(False, HoverSource.EXTERNAL)
        ctx.reset_mock()

        group.draw(ctx)

        ctx.stroke.assert_not_called()

    def test_selected_group_keeps_its_hover_outline(self):
        group, _canvas = _make_group()
        group.selected = True
        group.set_hovered(True, HoverSource.CANVAS)
        ctx = MagicMock()

        group.draw(ctx)

        ctx.stroke.assert_called_once()


class TestPartOutlineVisibility:
    def test_outline_is_hidden_while_not_hovered(self):
        element, _canvas = _make_part()
        ctx = MagicMock()

        element.draw_overlay(ctx)

        ctx.stroke.assert_not_called()

    def test_outline_is_drawn_while_hovered(self):
        element, _canvas = _make_part()
        element.set_hovered(True, HoverSource.EXTERNAL)
        ctx = MagicMock()

        element.draw_overlay(ctx)

        ctx.stroke.assert_called_once()

    def test_outline_stays_while_any_source_hovers(self):
        element, _canvas = _make_part()
        element.set_hovered(True, HoverSource.CANVAS)
        element.set_hovered(True, HoverSource.EXTERNAL)
        element.set_hovered(False, HoverSource.CANVAS)
        ctx = MagicMock()

        element.draw_overlay(ctx)

        ctx.stroke.assert_called_once()

        element.set_hovered(False, HoverSource.EXTERNAL)
        ctx.reset_mock()

        element.draw_overlay(ctx)

        ctx.stroke.assert_not_called()

    def test_selected_part_keeps_its_hover_outline(self):
        element, _canvas = _make_part()
        element.selected = True
        element.set_hovered(True, HoverSource.EXTERNAL)
        ctx = MagicMock()

        element.draw_overlay(ctx)

        ctx.stroke.assert_called_once()

    def test_hidden_part_hides_outline_when_hovered(self):
        element, _canvas = _make_part()
        element.visible = False
        element.set_hovered(True, HoverSource.EXTERNAL)
        ctx = MagicMock()

        element.draw_overlay(ctx)

        ctx.stroke.assert_not_called()


def _frame_bounds(ctx: MagicMock) -> tuple[float, float, float, float]:
    """The bounding box of the path a mocked context was asked to stroke."""
    xs: list[float] = []
    ys: list[float] = []
    for call in ctx.method_calls:
        name, args, _kwargs = call
        if name in ("move_to", "line_to"):
            xs.append(args[0])
            ys.append(args[1])
    return min(xs), min(ys), max(xs), max(ys)


class TestSelectedHoverFrame:
    def test_selected_frame_sits_outside_the_item_bounds(self):
        element, _canvas = _make_part()
        element.selected = False
        hovered_ctx = MagicMock()
        element.set_hovered(True, HoverSource.EXTERNAL)
        element.draw_overlay(hovered_ctx)
        loose = _frame_bounds(hovered_ctx)

        element.selected = True
        selected_ctx = MagicMock()
        element.draw_overlay(selected_ctx)
        tight = _frame_bounds(selected_ctx)

        # The local unit square maps to a 1x1 screen rect here, so the
        # selected frame has to be wider on every side.
        assert tight[0] < loose[0]
        assert tight[1] < loose[1]
        assert tight[2] > loose[2]
        assert tight[3] > loose[3]


class TestCanvasGroupHover:
    def _make_canvas(self) -> tuple[Canvas, MagicMock]:
        canvas = Canvas.__new__(Canvas)
        canvas._hovered_elem = None
        canvas._hovered_region = ElementRegion.NONE
        canvas._selection_mode = SelectionMode.NONE
        canvas._selection_group = None
        canvas._group_hovered = False
        canvas.get_selected_elements = MagicMock(return_value=[])
        canvas.queue_draw = MagicMock()
        root = MagicMock()
        canvas.root = root
        return canvas, root

    def test_canvas_hover_sets_and_clears_the_group_state(self):
        canvas, root = self._make_canvas()
        group = ShrinkWrapGroup(canvas=canvas)
        root.get_elem_hit.return_value = group

        assert canvas._update_hover_state(10.0, 10.0) is True
        assert group.hovered is True

        root.get_elem_hit.return_value = None

        assert canvas._update_hover_state(20.0, 20.0) is True
        assert group.hovered is False


@pytest.mark.ui
class TestTreeItemHover:
    def test_hovering_a_group_row_reports_the_group(self):
        doc = Doc()
        group = Group("Group")
        doc.add_child(group)
        tree = DocumentTree()
        tree.set_doc(doc)
        events: list[Group | None] = []

        def on_hover(sender, item):
            events.append(item)

        tree.item_hovered.connect(on_hover)
        row = tree.find_row(group.uid)
        assert row is not None

        tree.on_row_hover(row.spec, True)
        assert events[-1] is group

        tree.on_row_hover(row.spec, False)
        assert events[-1] is None

    def test_hovering_a_part_row_reports_the_part(self):
        doc = Doc()
        part = WorkPiece("Part")
        doc.add_child(part)
        tree = DocumentTree()
        tree.set_doc(doc)
        events: list[WorkPiece | None] = []

        def on_hover(sender, item):
            events.append(item)

        tree.item_hovered.connect(on_hover)
        row = tree.find_row(part.uid)
        assert row is not None

        tree.on_row_hover(row.spec, True)
        assert events[-1] is part

        tree.on_row_hover(row.spec, False)
        assert events[-1] is None

    def test_part_row_motion_reports_hover_changes(self):
        doc = Doc()
        part = WorkPiece("Part")
        doc.add_child(part)
        tree = DocumentTree()
        tree.set_doc(doc)
        events: list = []
        tree.item_hovered.connect(
            lambda sender, item: events.append(item), weak=False
        )
        row = tree.find_row(part.uid)
        assert row is not None

        row._on_motion_enter(None, 0.0, 0.0)
        assert events[-1] is part

        row._on_motion_leave(None)
        assert events[-1] is None

    def test_group_row_motion_reports_hover_changes(self):
        doc = Doc()
        group = Group("Group")
        doc.add_child(group)
        tree = DocumentTree()
        tree.set_doc(doc)
        events: list = []
        tree.item_hovered.connect(
            lambda sender, item: events.append(item), weak=False
        )
        row = tree.find_row(group.uid)
        assert row is not None

        row._on_motion_enter(None, 0.0, 0.0)
        assert events[-1] is group

        row._on_motion_leave(None)
        assert events[-1] is None
