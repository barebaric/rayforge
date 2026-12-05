"""Turns a document into rows, following the node registry.

The walk knows how to descend: a node type names the items underneath
one item, and the walk asks the registry how to draw each of them.
What a section lists, and in which order, is the section's own
declaration, so this module never names a kind or a section itself.

Recursion lives here rather than in a builder so that no two
declarations have to know about each other: a container returns its
children as model items and never learns how they are drawn.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from gettext import ngettext

from ....core.doc import Doc
from ..specs import NodeSpec, TreeState
from .registry import NodeRegistry, Section, node_registry


def build_rows(
    doc: Doc,
    overrides: Mapping[str, bool] | None = None,
    selected: Iterable[str] = (),
    registry: NodeRegistry = node_registry,
) -> list[NodeSpec]:
    """Every visible row of *doc*, in display order.

    ``overrides`` holds the fold decisions the user made explicitly;
    anything it does not name follows the default its node type
    declares. ``registry`` is a parameter so a test can walk a registry
    of its own without touching the one the app uses.
    """
    state = TreeState(
        doc,
        overrides or {},
        selected,
        default_expanded=registry.expanded_default,
    )
    rows: list[NodeSpec] = []
    for section in registry.sections():
        rows += section_rows(section, state, registry)
    return rows


def section_rows(
    section: Section,
    state: TreeState,
    registry: NodeRegistry,
) -> list[NodeSpec]:
    """One section: its header, then its items if it is unfolded."""
    items = list(section.items(state))
    rows = [_header(section, len(items), state)]
    if not state.expanded("section", section.name, section=section.name):
        return rows
    if not items:
        rows.append(_placeholder(section.name, section.empty_hint))
        return rows
    for item in items:
        rows += item_rows(item, 0, state, registry)
    return rows


def item_rows(
    item: object,
    depth: int,
    state: TreeState,
    registry: NodeRegistry,
) -> list[NodeSpec]:
    """The row for *item*, followed by what it folds out into.

    An item no node type claims yields nothing rather than an error: a
    document may hold a kind this build does not draw, and the rest of
    the tree should still appear.
    """
    node_type = registry.for_model(item)
    if node_type is None or node_type.spec is None:
        return []
    spec = node_type.spec(item, depth, state)
    if not spec.has_children:
        return [spec]
    spec = replace(spec, expanded=state.expanded(node_type.kind, spec.uid))
    if not spec.expanded or node_type.children is None:
        return [spec]
    rows = [spec]
    for child in node_type.children(item):
        rows += item_rows(child, depth + 1, state, registry)
    return rows


def child_rows(
    items: Sequence[object],
    depth: int,
    state: TreeState,
    registry: NodeRegistry = node_registry,
) -> list[NodeSpec]:
    """The rows for a list of model items, in order."""
    rows: list[NodeSpec] = []
    for item in items:
        rows += item_rows(item, depth, state, registry)
    return rows


def _header(section: Section, count: int, state: TreeState) -> NodeSpec:
    """The section's own row, with its item count as a subtitle."""
    singular, plural = section.noun
    return NodeSpec(
        kind="section",
        uid=f"section:{section.name}",
        section=section.name,
        label=section.title,
        subtitle=ngettext(singular, plural, count).format(n=count),
        selectable=False,
        has_children=True,
        expanded=state.expanded("section", section.name, section=section.name),
        add_tooltip=section.add_tooltip,
    )


def _placeholder(name: str, hint: str) -> NodeSpec:
    """The dimmed hint shown instead of items in an empty section."""
    return NodeSpec(
        kind="placeholder",
        uid=f"placeholder:{name}",
        label=hint,
        selectable=False,
    )
