"""Tests for showing a group's dashed outline only while it is hovered."""

from unittest.mock import MagicMock

import pytest
from raygeo.geo import Matrix

from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.doceditor.tree.document_tree import DocumentTree
from rayforge.ui_gtk.canvas.canvas import Canvas, SelectionMode
from rayforge.ui_gtk.canvas.element import HoverSource
from rayforge.ui_gtk.canvas.region import ElementRegion
from rayforge.ui_gtk.canvas.shrinkwrap import ShrinkWrapGroup


class _FakeCanvas:
    def __init__(self):
        self.view_transform = Matrix.identity()
        self.draws = 0

    def queue_draw(self):
        self.draws += 1


def _make_group() -> tuple[ShrinkWrapGroup, _FakeCanvas]:
    canvas = _FakeCanvas()
    group = ShrinkWrapGroup(canvas=canvas)
    return group, canvas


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

    def test_selected_group_hides_outline_when_hovered(self):
        group, _canvas = _make_group()
        group.selected = True
        group.set_hovered(True, HoverSource.CANVAS)
        ctx = MagicMock()

        group.draw(ctx)

        ctx.stroke.assert_not_called()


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
class TestTreeGroupHover:
    def test_hovering_a_group_row_reports_the_group(self):
        doc = Doc()
        group = Group("Group")
        doc.add_child(group)
        tree = DocumentTree()
        tree.set_doc(doc)
        events: list[Group | None] = []

        def on_hover(sender, group):
            events.append(group)

        tree.group_hovered.connect(on_hover)
        row = tree.find_row(group.uid)
        assert row is not None

        tree.on_row_hover(row.spec, True)
        assert events[-1] is group

        tree.on_row_hover(row.spec, False)
        assert events[-1] is None

    def test_group_row_motion_reports_hover_changes(self):
        doc = Doc()
        group = Group("Group")
        doc.add_child(group)
        tree = DocumentTree()
        tree.set_doc(doc)
        events: list = []
        tree.group_hovered.connect(
            lambda sender, group: events.append(group), weak=False
        )
        row = tree.find_row(group.uid)
        assert row is not None

        row._on_motion_enter(None, 0.0, 0.0)
        assert events[-1] is group

        row._on_motion_leave(None)
        assert events[-1] is None
