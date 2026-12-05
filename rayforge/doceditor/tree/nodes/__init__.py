"""The tree's node types, declared rather than hardcoded.

Importing this package registers the kinds and sections the tree ships
with, so anything that imports the tree gets a usable registry. A module
that adds a kind calls :func:`~.registry.NodeRegistry.register` with its
own declaration; it does not edit the walk or the view.

The widget half is registered from :mod:`rayforge.doceditor.tree.tree`,
which is the only module that may need GTK for a row class.
"""

from .defaults import KINDS, SECTIONS, register_defaults
from .registry import NodeRegistry, NodeType, Section, node_registry
from .walk import build_rows, child_rows, item_rows, section_rows

register_defaults()

__all__ = [
    "KINDS",
    "SECTIONS",
    "NodeRegistry",
    "NodeType",
    "Section",
    "build_rows",
    "child_rows",
    "item_rows",
    "node_registry",
    "register_defaults",
    "section_rows",
]
