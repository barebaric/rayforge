"""What the tree can show, declared rather than hardcoded.

A node type states which model class it draws, how to build that row,
and which items sit underneath it. A section states which model items it
lists at its top level, in which order, and which draggable kinds that
top level accepts.

The walk reads these declarations instead of branching on the model
class, so a kind that is declared here is drawn and counted without any
other module learning about it.

This module is a leaf: it imports nothing from the tree's row builders,
so a module that declares a kind can import both this and the builders
without a cycle. It also imports no GTK, so the whole shape of the tree
stays testable without a display.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

#: Builds the row for one model item. The row type is not named here so
#: this module stays free of the tree's row builders, which is what lets
#: a declaration import both without a cycle.
SpecBuilder = Callable[..., Any]

#: The model items underneath one item, in display order. Returning
#: items rather than rows keeps recursion in the walk: a node type never
#: needs to know how its children are drawn.
ChildBuilder = Callable[[Any], Sequence[Any]]

#: Whether a section lists a given model item at its top level.
Contains = Callable[[Any], bool]

#: Whether a node type claims a given item. A kind that wraps a model
#: object together with its parent (a target, a feature) needs this
#: rather than a class match, because the item it draws is a pair.
Matches = Callable[[Any], bool]

#: The model items a section lists, header excluded.
SectionItems = Callable[[Any], Sequence[Any]]


@dataclass(frozen=True)
class NodeType:
    """One kind of row the tree can show.

    ``kind`` is the row's kind string, which is also the key the view
    looks its widget class up by. ``model_type`` is the class this kind
    draws; the walk asks by class and follows the MRO, so declaring a
    base class covers subclasses that register nothing themselves.

    ``children`` names the items underneath one item, or None for a
    leaf. ``expanded`` is whether rows of this kind start unfolded.
    """

    kind: str
    #: None for a kind the walk builds itself rather than from a model
    #: item, such as a section header.
    spec: SpecBuilder | None = None
    #: The model class this kind draws. A kind that draws something
    #: other than a bare model object states ``matches`` instead.
    model_type: type | None = None
    matches: Matches | None = None
    children: ChildBuilder | None = None
    expanded: bool = False

    def claims(self, item: Any) -> bool:
        """Whether this kind draws *item*."""
        if self.matches is not None:
            return self.matches(item)
        return self.model_type is not None and isinstance(
            item, self.model_type
        )


@dataclass(frozen=True)
class Section:
    """One top-level list of the tree.

    ``empty_hint`` is shown instead of items while the section has none,
    so the wording is the section's own. ``contains`` decides which of a
    container's children belong here, which is what lets a section stay
    unaware of the kinds that are not its own.

    ``holds`` names the draggable kinds the section's top level accepts,
    which is how a drag learns that a position among its rows is real.
    ``order`` places it: sections sort by it, and the values are spaced
    so one can be slotted between two others.
    """

    name: str
    title: str
    noun: tuple[str, str]
    empty_hint: str
    add_tooltip: str
    items: SectionItems
    contains: Contains
    holds: tuple[str, ...] = ()
    order: int = 0


class NodeRegistry:
    """The node types and sections the tree knows about."""

    def __init__(self) -> None:
        self._kinds: dict[str, NodeType] = {}
        self._models: dict[type, NodeType] = {}
        self._sections: list[Section] = []
        self._row_classes: dict[str, type] = {}

    # ── Node types ────────────────────────────────────────────────

    def register(self, node_type: NodeType) -> NodeType:
        """Declares a node type, replacing a kind of the same name."""
        self._kinds[node_type.kind] = node_type
        if node_type.model_type is not None:
            self._models[node_type.model_type] = node_type
        return node_type

    def node_type(self, kind: str) -> NodeType | None:
        """The node type registered under *kind*, if any."""
        return self._kinds.get(kind)

    def for_model(self, item: Any) -> NodeType | None:
        """The node type that draws *item*.

        A kind that claims an item shape of its own (a pair of step and
        target) answers first; otherwise the lookup follows the MRO, so
        a kind declared for a base class also draws its subclasses.
        """
        for node_type in self._kinds.values():
            if node_type.matches is not None and node_type.matches(item):
                return node_type
        for cls in type(item).__mro__:
            found = self._models.get(cls)
            if found is not None:
                return found
        return None

    def expanded_default(self, kind: str) -> bool:
        """Whether rows of *kind* start unfolded."""
        found = self._kinds.get(kind)
        return found.expanded if found is not None else False

    def kinds(self) -> Iterator[str]:
        """Every registered kind."""
        return iter(self._kinds)

    # ── Sections ──────────────────────────────────────────────────

    def register_section(self, section: Section) -> Section:
        """Declares a top-level section."""
        self._sections.append(section)
        return section

    def sections(self) -> list[Section]:
        """Every section, in display order."""
        return sorted(self._sections, key=lambda it: it.order)

    def section_holds(self, section: str | None, kind: str) -> bool:
        """Whether the top-level list of *section* takes *kind*."""
        for candidate in self._sections:
            if candidate.name == section:
                return kind in candidate.holds
        return False

    # ── Row classes ───────────────────────────────────────────────

    def register_row(self, kind: str, row_class: type) -> None:
        """Declares the widget that paints rows of *kind*."""
        self._row_classes[kind] = row_class

    def row_class(self, kind: str) -> type | None:
        """The widget class for *kind*, if one is registered."""
        return self._row_classes.get(kind)

    def kinds_without_rows(self) -> set[str]:
        """Kinds a node type declares but no widget can draw."""
        return set(self._kinds) - set(self._row_classes)


#: The one registry the tree reads.
node_registry = NodeRegistry()
