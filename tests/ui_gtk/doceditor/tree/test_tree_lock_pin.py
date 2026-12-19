# flake8: noqa: E402
"""Tests for locking parts and keeping them on top from the tree."""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")

import pytest

from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.document_tree import DocumentTree


@pytest.mark.ui
def test_lock_toggle_requests_lock_and_unlock():
    part = WorkPiece("Part")
    doc = Doc()
    doc.add_child(part)
    tree = DocumentTree()
    tree.set_doc(doc)
    requests: list[tuple[object, bool]] = []
    tree.locked_toggled.connect(
        lambda sender, item, locked: requests.append((item, locked)),
        weak=False,
    )

    row = tree.find_row(part.uid)
    assert row is not None
    assert row.spec.lock is True
    assert row.spec.locked is False

    tree.on_lock_toggled(row.spec)
    assert requests == [(part, True)]

    part.set_locked(True)
    row = tree.find_row(part.uid)
    assert row is not None
    assert row.spec.locked is True

    tree.on_lock_toggled(row.spec)
    assert requests == [(part, True), (part, False)]


@pytest.mark.ui
def test_keep_on_top_toggle_requests_state_change():
    group = Group("Reference")
    group.add_child(WorkPiece("Outline"))
    doc = Doc()
    doc.add_child(group)
    tree = DocumentTree()
    tree.set_doc(doc)
    requests: list[tuple[object, bool]] = []
    tree.keep_on_top_toggled.connect(
        lambda sender, item, on: requests.append((item, on)),
        weak=False,
    )

    row = tree.find_row(group.uid)
    assert row is not None
    assert row.spec.pin is True
    assert row.spec.pinned is False

    tree.on_pin_toggled(row.spec)
    assert requests == [(group, True)]

    group.set_keep_on_top(True)
    row = tree.find_row(group.uid)
    assert row is not None
    assert row.spec.pinned is True

    tree.on_pin_toggled(row.spec)
    assert requests == [(group, True), (group, False)]
