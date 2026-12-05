# flake8: noqa: E402
"""UI tests for the row widgets behind the node registry.

The registry is GTK-free, so the backend suite can prove that a declared
kind appears without owning a widget. What it cannot prove is that every
shipped kind has one: the row classes are registered by the view module,
and importing it needs a display toolkit. That half of the contract is
checked here.
"""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")

import pytest

from rayforge.doceditor.tree import tree as tree_view
from rayforge.doceditor.tree.nodes import node_registry


@pytest.mark.ui
def test_every_shipped_kind_has_a_row_class():
    """The registry the app uses must be paintable in full.

    Importing the view is what registers the widgets, so a missing one
    would otherwise surface as a LookupError on refresh.
    """
    assert tree_view._row_class_for("step") is not None
    assert node_registry.kinds_without_rows() == set()
