"""The four sections of the document tree.

A section is a header row, a group of top-level rows, and the placeholder
that stands in when the group is empty. The sections differ only in what
they list, so each is described by data — a name, a title, and a
function returning the top-level row classes and their items — and the
walker below is shared.

The three fixed sections name their row class; the parts section asks
:data:`CONTENT_ROWS`, because a part may be a group or a workpiece. A new
top-level group is one entry in :data:`SECTIONS`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from gettext import gettext as _
from typing import TYPE_CHECKING

from ...core.doc import Doc
from ...core.group import Group
from ...core.workpiece import WorkPiece
from .context import RowContext
from .group_node import GroupNode
from .placeholder_node import Placeholder, PlaceholderNode
from .section_node import SectionNode
from .setup_node import SetupNode
from .stock_node import StockNode
from .workflow_node import WorkflowNode
from .workpiece_node import WorkPieceNode

if TYPE_CHECKING:
    from .node import NodeRow


@dataclass(frozen=True)
class SectionSpec:
    """One top-level section of the tree."""

    name: str
    title: str
    add_tooltip: str
    #: The rows the section lists, as (row class, items) pairs.
    entries: Callable[[Doc], list[tuple[type, list]]]
    #: What the section says when it has nothing to list.
    empty_hint: str
    #: How many items the header counts.
    count: Callable[[Doc], int]
    #: Singular and plural form of the counted noun.
    noun: tuple[str, str]


def _stock_entries(doc: Doc) -> list[tuple[type, list]]:
    return [(StockNode, doc.stock_items)]


def _part_entries(doc: Doc) -> list[tuple[type, list]]:
    return [(row_class_for(item), [item]) for item in doc.content_items]


def _setup_entries(doc: Doc) -> list[tuple[type, list]]:
    return [(SetupNode, doc.setups)]


def _workflow_entries(doc: Doc) -> list[tuple[type, list]]:
    return [(WorkflowNode, doc.workflows)]


SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "stock",
        _("Stock"),
        _("Add stock"),
        _stock_entries,
        _("No stock yet"),
        lambda doc: len(doc.stock_items),
        ("{n} stock item", "{n} stock items"),
    ),
    SectionSpec(
        "parts",
        _("Parts"),
        _("Import parts"),
        _part_entries,
        _("No parts yet"),
        lambda doc: len(doc.all_workpieces),
        ("{n} part", "{n} parts"),
    ),
    SectionSpec(
        "setups",
        _("Setups"),
        _("Add setup"),
        _setup_entries,
        _("No setups yet"),
        lambda doc: len(doc.setups),
        ("{n} setup", "{n} setups"),
    ),
    SectionSpec(
        "operations",
        _("Operations"),
        _("Add workflow"),
        _workflow_entries,
        _("No workflows yet"),
        lambda doc: len(doc.workflows),
        ("{n} workflow", "{n} workflows"),
    ),
)


#: Which row class draws which kind of top-level content item. This is
#: the one place the tree says how a model type is shown; a new kind of
#: content is one entry here plus the row class itself.
CONTENT_ROWS: dict[type, type[NodeRow]] = {
    Group: GroupNode,
    WorkPiece: WorkPieceNode,
}


def row_class_for(item) -> type[NodeRow]:
    """The row class that renders a top-level content item."""
    try:
        return CONTENT_ROWS[type(item)]
    except KeyError:
        raise LookupError(
            f"{type(item).__name__} is not registered as tree content; "
            "add it to CONTENT_ROWS next to its row class"
        ) from None


def build_rows(doc: Doc, context: RowContext) -> list[NodeRow]:
    """The whole tree as a flat row list, in display order."""
    rows: list[NodeRow] = []
    for section in SECTIONS:
        rows.extend(_section_rows(doc, context, section))
    return rows


def _section_rows(
    doc: Doc, context: RowContext, section: SectionSpec
) -> list[NodeRow]:
    header = context.make(SectionNode, section, 0)
    if not context.expansion.is_expanded(SectionNode, section.name):
        return [header]
    rows: list[NodeRow] = [header]
    entries = section.entries(doc)
    if not any(items for _cls, items in entries):
        rows.append(
            PlaceholderNode(
                Placeholder(section.name, section.empty_hint),
                context=context,
            )
        )
        return rows
    for row_class, items in entries:
        rows.extend(context.extend(row_class, items, 0))
    return rows
