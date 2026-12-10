# flake8: noqa: E402
"""UI tests for keeping the document tree's scroll position."""

import time

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")

import pytest
from gi.repository import GLib, Gtk

from rayforge.core.doc import Doc
from rayforge.core.workflow import WorkflowByStep
from rayforge.doceditor.tree.document_tree import DocumentTree


def process_events_for_duration(duration_sec: float):
    """Processes pending GTK events for the given duration."""
    end_time = time.monotonic() + duration_sec
    context = GLib.main_context_default()
    while time.monotonic() < end_time:
        while context.pending():
            context.iteration(False)
        time.sleep(0.01)


def _last_focusable(widget: Gtk.Widget) -> Gtk.Widget | None:
    """The last focusable descendant of a widget, in tree order."""
    result: Gtk.Widget | None = None
    child = widget.get_first_child()
    while child is not None:
        if child.get_focusable() and child.get_visible():
            result = child
        nested = _last_focusable(child)
        if nested is not None:
            result = nested
        child = child.get_next_sibling()
    return result


def _is_inside(widget: Gtk.Widget | None, ancestor: Gtk.Widget) -> bool:
    """Whether the widget is the ancestor or one of its descendants."""
    while widget is not None:
        if widget is ancestor:
            return True
        widget = widget.get_parent()
    return False


@pytest.mark.ui
def test_refresh_keeps_scroll_when_a_workflow_is_toggled():
    """Toggling a workflow must not send the sidebar back to the top."""
    doc = Doc()
    workflows = [doc.workflows[0]]
    for number in range(40):
        workflows.append(
            doc.add_workflow(WorkflowByStep(f"Workflow {number}"))
        )

    tree = DocumentTree()
    tree.set_doc(doc)

    window = Gtk.Window()
    window.set_default_size(300, 400)
    window.set_child(tree)
    window.present()
    try:
        process_events_for_duration(0.5)

        adjustment = tree.tree_widget.get_vadjustment()
        assert adjustment.get_upper() > adjustment.get_page_size()

        target = workflows[20]
        row = tree.find_row(target.uid)
        assert row is not None
        eye = _last_focusable(row)
        assert eye is not None
        eye.grab_focus()
        process_events_for_duration(0.4)

        scroll = adjustment.get_value()
        assert scroll > 0

        target.set_visible(False)
        process_events_for_duration(0.4)

        assert adjustment.get_value() >= scroll - 10
        new_row = tree.find_row(target.uid)
        assert new_row is not None
        focus = window.get_focus()
        assert focus is not None
        assert _is_inside(focus, new_row)
    finally:
        window.destroy()
