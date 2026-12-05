# flake8: noqa: E402
"""UI tests for the inline rename entry of the tree rows."""

import time
import uuid

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Adw", "1")

import pytest
from gi.repository import Adw, Gdk, GLib, Gtk

from rayforge.core.doc import Doc
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.document_tree import DocumentTree


def _pump(seconds: float = 0.2) -> None:
    end = time.monotonic() + seconds
    context = GLib.main_context_default()
    while time.monotonic() < end:
        while context.pending():
            context.iteration(False)
        time.sleep(0.01)


def _walk(widget):
    yield widget
    child = widget.get_first_child()
    while child is not None:
        yield from _walk(child)
        child = child.get_next_sibling()


def _find_entry(widget):
    return next((w for w in _walk(widget) if isinstance(w, Gtk.Entry)), None)


def _build_row():
    """A part row inside a real tree, the row, and the names it reports."""
    doc = Doc()
    workpiece = WorkPiece("Part")
    doc.add_child(workpiece)
    tree = DocumentTree()
    tree.set_doc(doc)
    row = tree.find_row(workpiece.uid)
    assert row is not None
    renames: list[str] = []
    tree.rename_requested.connect(
        lambda sender, uid, name: renames.append(name), weak=False
    )
    return tree, row, renames


def _make_row():
    """A row plus the names it reports, for a test with no own window."""
    _tree, row, renames = _build_row()
    return row, renames


def _start_rename(row):
    row.start_rename()
    entry = _find_entry(row)
    assert entry is not None
    return entry


@pytest.mark.ui
def test_enter_commits_and_removes_the_entry():
    row, renames = _make_row()
    entry = _start_rename(row)

    entry.set_text("Renamed")
    entry.emit("activate")
    _pump()

    assert _find_entry(row) is None
    assert row._name_label is not None and row._name_label.get_visible()
    assert renames == ["Renamed"]


@pytest.mark.ui
def test_escape_cancels_the_rename():
    row, renames = _make_row()
    entry = _start_rename(row)

    entry.set_text("Renamed")
    controller = next(
        c
        for c in entry.observe_controllers()
        if isinstance(c, Gtk.EventControllerKey)
    )
    handled = controller.emit("key-pressed", Gdk.KEY_Escape, 0, 0)
    _pump()

    assert handled
    assert _find_entry(row) is None
    assert row._name_label is not None and row._name_label.get_visible()
    assert renames == []


def _wait_for(predicate, timeout: float = 3.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        _pump(0.05)
    return predicate()


def _application_id(purpose: str) -> str:
    """An application id that GTK accepts.

    A D-Bus name component may not start with a digit, and GTK drops an
    id it considers invalid instead of refusing it. The application is
    then anonymous, and an anonymous one exports itself at a fixed
    object path: a second anonymous application in the same process
    fails to register. A uuid's hex may well start with a digit, so the
    id gets a letter of its own.
    """
    return f"org.rayforge.test.{purpose}.a{uuid.uuid4().hex}"


@pytest.mark.ui
def test_tabbing_out_commits_and_removes_the_entry():
    """Focus leaving the inline entry finishes the rename."""
    app = Adw.Application(application_id=_application_id("rename"))
    app.register(None)
    app.activate()
    window = Gtk.ApplicationWindow(application=app)
    _tree, row, renames = _build_row()
    row.unparent()
    button = Gtk.Button(label="Elsewhere")

    listbox = Gtk.ListBox()
    listbox.set_selection_mode(Gtk.SelectionMode.NONE)
    listbox.append(row)
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
    box.append(listbox)
    box.append(button)
    window.set_child(box)
    window.present()

    try:
        assert _wait_for(window.get_mapped)

        entry = _start_rename(row)
        assert _wait_for(
            lambda: not isinstance(window.get_focus(), Gtk.ListBoxRow)
        )

        entry.set_text("Renamed")
        button.grab_focus()
        assert _wait_for(lambda: _find_entry(row) is None)

        assert row._name_label is not None and row._name_label.get_visible()
        assert renames == ["Renamed"]
    finally:
        window.destroy()
        app.quit()


@pytest.mark.ui
def test_a_refresh_does_not_show_the_label_and_the_entry_together():
    """A model change during a rename must not un-hide the label.

    The in-place refresh sets the label's text and makes it visible, so
    without a guard the row shows the old name next to the open entry.
    """
    tree, row, _renames = _build_row()
    entry = _start_rename(row)
    label = row._name_label
    assert label is not None and not label.get_visible()

    tree.refresh()

    assert tree.find_row(row.spec.uid) is row
    assert _find_entry(row) is entry
    assert not label.get_visible()

    entry.emit("activate")
    _pump()
    assert label.get_visible()


@pytest.mark.ui
def test_a_second_rename_does_not_stack_a_second_entry():
    tree, row, _renames = _build_row()
    _start_rename(row)
    row.start_rename()

    entries = [w for w in _walk(row) if isinstance(w, Gtk.Entry)]
    assert len(entries) == 1
    tree.tree_widget.clear()
