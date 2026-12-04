# flake8: noqa: E402
"""Tests for toggling visibility from the document tree."""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")

import pytest

from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.item import DocItem
from rayforge.core.stock import StockItem
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.document_tree import DocumentTree


def _make_tree(*parts: WorkPiece) -> tuple[DocumentTree, Doc]:
    doc = Doc()
    for part in parts:
        doc.add_child(part)
    tree = DocumentTree()
    tree.set_doc(doc)
    return tree, doc


def _select(tree: DocumentTree, item: DocItem, toggle: bool = False):
    row = tree.find_row(item.uid)
    assert row is not None
    tree.on_row_activated(row.spec, row=row, toggle=toggle)


def _press_space(tree: DocumentTree) -> bool:
    return tree.activate_action("tree.toggle-visibility", None)


def _record_requests(tree: DocumentTree):
    requests: list[tuple[list[DocItem], bool]] = []

    def on_request(sender, items, visible):
        requests.append((items, visible))

    tree.visibility_toggle_requested.connect(on_request, weak=False)
    return requests


@pytest.mark.ui
def test_space_hides_a_selected_visible_part():
    part = WorkPiece("Part")
    tree, _doc = _make_tree(part)
    requests = _record_requests(tree)
    _select(tree, part)

    assert _press_space(tree) is True
    assert requests == [([part], False)]


@pytest.mark.ui
def test_space_shows_selected_hidden_parts():
    first, second = WorkPiece("First"), WorkPiece("Second")
    first.visible = False
    second.visible = False
    tree, _doc = _make_tree(first, second)
    requests = _record_requests(tree)
    _select(tree, first)
    _select(tree, second, toggle=True)

    assert _press_space(tree) is True
    assert requests == [([first, second], True)]


@pytest.mark.ui
def test_space_hides_all_when_any_selected_part_is_visible():
    first, second = WorkPiece("First"), WorkPiece("Second")
    second.visible = False
    tree, _doc = _make_tree(first, second)
    requests = _record_requests(tree)
    _select(tree, first)
    _select(tree, second, toggle=True)

    assert _press_space(tree) is True
    assert requests == [([first, second], False)]


@pytest.mark.ui
def test_space_toggles_a_selected_group():
    group = Group("Group")
    group.add_child(WorkPiece("Child"))
    doc = Doc()
    doc.add_child(group)
    tree = DocumentTree()
    tree.set_doc(doc)
    requests = _record_requests(tree)
    _select(tree, group)

    assert _press_space(tree) is True
    assert requests == [([group], False)]


@pytest.mark.ui
def test_space_toggles_a_selected_stock_item():
    stock = StockItem("asset-uid", "Stock")
    doc = Doc()
    doc.add_child(stock)
    tree = DocumentTree()
    tree.set_doc(doc)
    requests = _record_requests(tree)
    _select(tree, stock)

    assert _press_space(tree) is True
    assert requests == [([stock], False)]


@pytest.mark.ui
def test_space_toggles_a_selected_workflow():
    tree, doc = _make_tree()
    requests = _record_requests(tree)
    _select(tree, doc.workflows[0])

    assert _press_space(tree) is True
    assert requests == [([doc.workflows[0]], False)]


@pytest.mark.ui
def test_space_toggles_items_of_different_kinds_together():
    stock = StockItem("asset-uid", "Stock")
    group = Group("Group")
    group.add_child(WorkPiece("Child"))
    doc = Doc()
    doc.add_child(stock)
    doc.add_child(group)
    tree = DocumentTree()
    tree.set_doc(doc)
    requests = _record_requests(tree)
    _select(tree, group)
    _select(tree, stock, toggle=True)

    assert _press_space(tree) is True
    assert requests == [([stock, group], False)]


@pytest.mark.ui
def test_space_is_disabled_without_a_toggleable_selection():
    tree, doc = _make_tree()
    requests = _record_requests(tree)

    setup = doc.setups[0]
    row = tree.find_row(setup.uid)
    assert row is not None
    tree.on_row_activated(row.spec, row=row)

    assert tree._visibility_action.get_enabled() is False
    _press_space(tree)
    assert requests == []
