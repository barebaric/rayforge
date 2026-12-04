"""Builds the visible rows of the document tree.

The tree is one flat list of rows in four sections. Section membership
is a property of the model (a stock item is stock, a workflow is an
operation), so the builder walks the document rather than any view
state; expansion decides how deep each walk goes.

Every builder returns :class:`NodeSpec`-carrying rows in display order,
which is what :meth:`TreeWidget.reconcile` diffs against the previous
list. Nothing here mutates the document.
"""

from __future__ import annotations

from collections.abc import Sequence
from gettext import gettext as _
from gettext import ngettext

from ...core.doc import Doc
from ...core.group import Group
from ...core.workpiece import WorkPiece
from .expansion import ExpansionState
from .group_node import GroupNode
from .node import NodeRow
from .placeholder_node import PlaceholderNode
from .section_node import SectionNode
from .setup_node import SetupNode
from .stock_node import StockNode
from .workflow_node import WorkflowNode
from .workpiece_node import WorkPieceNode

# Sections in display order, with their header label.
_SECTIONS: tuple[tuple[str, str], ...] = (
    ("stock", _("Stock")),
    ("parts", _("Parts")),
    ("setups", _("Setups")),
    ("operations", _("Operations")),
)

_LABELS: dict[str, str] = dict(_SECTIONS)


class RowBuilder:
    """Produces the tree's rows from a document and the view state."""

    def __init__(
        self,
        expansion: ExpansionState,
        selected: Sequence[str],
        callbacks,
        reuse=None,
    ):
        self._expansion = expansion
        self._selected = frozenset(selected)
        self._callbacks = callbacks
        self._reuse = reuse

    def build(self, doc: Doc) -> list[NodeRow]:
        """The full row list, in display order."""
        rows: list[NodeRow] = []
        self._append_stock(doc, rows)
        self._append_parts(doc, rows)
        self._append_setups(doc, rows)
        self._append_operations(doc, rows)
        return rows

    def _expanded(self, kind: str, uid: str) -> bool:
        return self._expansion.is_expanded(kind, uid)

    def _expanded_set(self, doc: Doc) -> frozenset[str]:
        """The uids that are unfolded, for the row builders that ask."""
        pairs: list[tuple[str, str]] = []
        for workflow in doc.workflows:
            pairs.append(("workflow", workflow.uid))
            for step in workflow.steps:
                pairs.append(("step", step.uid))
        for item in doc.content_items:
            pairs.extend(_foldable_pairs(item))
        return self._expansion.expanded_uids(pairs)

    def _section(self, name: str, subtitle: str, tooltip: str) -> SectionNode:
        return SectionNode(
            name,
            _LABELS[name],
            subtitle,
            self._expansion.is_expanded("section", name),
            tooltip,
            self._callbacks,
        )

    def _append_stock(self, doc: Doc, rows: list[NodeRow]) -> None:
        count = len(doc.stock_items)
        rows.append(
            self._section(
                "stock",
                ngettext("{n} stock item", "{n} stock items", count).format(
                    n=count
                ),
                _("Add stock"),
            )
        )
        if not self._expansion.is_expanded("section", "stock"):
            return
        if not doc.stock_items:
            rows.append(
                PlaceholderNode("stock", _("No stock yet"), self._callbacks)
            )
            return
        for stock in doc.stock_items:
            rows.append(StockNode(stock, 0, self._selected, self._callbacks))

    def _append_parts(self, doc: Doc, rows: list[NodeRow]) -> None:
        count = len(doc.all_workpieces)
        rows.append(
            self._section(
                "parts",
                ngettext("{n} part", "{n} parts", count).format(n=count),
                _("Import parts"),
            )
        )
        if not self._expansion.is_expanded("section", "parts"):
            return
        if not doc.content_items:
            rows.append(
                PlaceholderNode("parts", _("No parts yet"), self._callbacks)
            )
            return
        expanded = self._expanded_set(doc)
        for item in doc.content_items:
            if isinstance(item, Group):
                rows.extend(
                    _as_rows(
                        GroupNode.build_rows(
                            item,
                            0,
                            expanded,
                            self._selected,
                            self._callbacks,
                            reuse=self._reuse,
                        )
                    )
                )
            elif isinstance(item, WorkPiece):
                rows.extend(
                    _as_rows(
                        WorkPieceNode.build_rows(
                            item,
                            0,
                            expanded,
                            self._selected,
                            self._callbacks,
                            reuse=self._reuse,
                        )
                    )
                )

    def _append_setups(self, doc: Doc, rows: list[NodeRow]) -> None:
        count = len(doc.setups)
        rows.append(
            self._section(
                "setups",
                ngettext("{n} setup", "{n} setups", count).format(n=count),
                _("Add setup"),
            )
        )
        if not self._expansion.is_expanded("section", "setups"):
            return
        if not doc.setups:
            rows.append(
                PlaceholderNode("setups", _("No setups yet"), self._callbacks)
            )
            return
        for setup in doc.setups:
            rows.append(
                SetupNode(
                    setup,
                    selected=setup.uid in self._selected,
                    callbacks=self._callbacks,
                )
            )

    def _append_operations(self, doc: Doc, rows: list[NodeRow]) -> None:
        count = len(doc.workflows)
        rows.append(
            self._section(
                "operations",
                ngettext("{n} workflow", "{n} workflows", count).format(
                    n=count
                ),
                _("Add workflow"),
            )
        )
        if not self._expansion.is_expanded("section", "operations"):
            return
        if not doc.workflows:
            rows.append(
                PlaceholderNode(
                    "operations", _("No workflows yet"), self._callbacks
                )
            )
            return
        expanded = self._expanded_set(doc)
        for workflow in doc.workflows:
            rows.extend(
                _as_rows(
                    WorkflowNode.build_rows(
                        workflow,
                        0,
                        expanded,
                        self._selected,
                        self._callbacks,
                        reuse=self._reuse,
                    )
                )
            )


_LABELS = dict(_SECTIONS)


def _foldable_pairs(item) -> list[tuple[str, str]]:
    """The (kind, uid) pairs of the foldable rows inside a content item."""
    pairs: list[tuple[str, str]] = []
    if isinstance(item, Group):
        pairs.append(("group", item.uid))
        for child in item.children:
            pairs.extend(_foldable_pairs(child))
    elif isinstance(item, WorkPiece):
        pairs.append(("workpiece", item.uid))
    return pairs


def _as_rows(widgets) -> list[NodeRow]:
    """Narrows a builder result to the rows the tree reconciles."""
    return [widget for widget in widgets if isinstance(widget, NodeRow)]
