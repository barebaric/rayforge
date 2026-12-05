"""The kinds and sections the tree ships with.

Declaring a kind here is all it takes for the walk to draw it: the
builder paints the row and the section that lists its model class picks
it up. Nothing else in the tree names it, so a new kind is one entry
plus the widget that paints it.
"""

from __future__ import annotations

from gettext import gettext as _

from ....core.group import Group
from ....core.setup import Setup
from ....core.step import Step
from ....core.stock import StockItem
from ....core.workflow import Workflow
from ....core.workpiece import WorkPiece
from .. import specs
from .registry import NodeType, Section, node_registry

# ── Sections ──────────────────────────────────────────────────────
#
# The order values are spaced so a section can be slotted between two
# others without renumbering.

STOCK = Section(
    name="stock",
    title=_("Stock"),
    noun=(_("{n} stock item"), _("{n} stock items")),
    empty_hint=_("No stock yet"),
    add_tooltip=_("Add stock"),
    items=lambda state: state.doc.stock_items,
    contains=lambda item: isinstance(item, StockItem),
    order=100,
)

PARTS = Section(
    name="parts",
    title=_("Parts"),
    noun=(_("{n} part"), _("{n} parts")),
    empty_hint=_("No parts yet"),
    add_tooltip=_("Import parts"),
    items=lambda state: state.doc.content_items,
    contains=lambda item: isinstance(item, (Group, WorkPiece)),
    holds=("part", "group"),
    order=200,
)

SETUPS = Section(
    name="setups",
    title=_("Setups"),
    noun=(_("{n} setup"), _("{n} setups")),
    empty_hint=_("No setups yet"),
    add_tooltip=_("Add setup"),
    items=lambda state: state.doc.setups,
    contains=lambda item: isinstance(item, Setup),
    order=300,
)

OPERATIONS = Section(
    name="operations",
    title=_("Operations"),
    noun=(_("{n} workflow"), _("{n} workflows")),
    empty_hint=_("No workflows yet"),
    add_tooltip=_("Add workflow"),
    items=lambda state: state.doc.workflows,
    contains=lambda item: isinstance(item, Workflow),
    order=400,
)

# ── Node types ────────────────────────────────────────────────────

STOCK_NODE = NodeType(
    kind="stock",
    spec=specs.stock_spec,
    model_type=StockItem,
)

GROUP_NODE = NodeType(
    kind="group",
    spec=specs.group_spec,
    model_type=Group,
    children=specs.group_children,
    expanded=True,
)

PART_NODE = NodeType(
    kind="workpiece",
    spec=specs.workpiece_spec,
    model_type=WorkPiece,
    children=specs.workpiece_children,
)

SETUP_NODE = NodeType(
    kind="setup",
    spec=specs.setup_spec,
    model_type=Setup,
)

WORKFLOW_NODE = NodeType(
    kind="workflow",
    spec=specs.workflow_spec,
    model_type=Workflow,
    children=specs.workflow_children,
    expanded=True,
)

STEP_NODE = NodeType(
    kind="step",
    spec=specs.step_spec,
    model_type=Step,
    children=specs.step_children,
    expanded=True,
)

#: The section header is a row kind too, so its fold default lives with
#: the other kinds rather than in the section list.
SECTION_NODE = NodeType(
    kind="section",
    expanded=True,
)

#: A dimmed hint standing in for the items of an empty section.
PLACEHOLDER_NODE = NodeType(
    kind="placeholder",
)

#: A target row and a feature row draw a pair of model objects, because
#: neither the target nor the feature carries the identity the row needs
#: on its own. They claim their pair shape instead of a model class.
#: A target is a (step, part-or-group) pair.
TARGET_NODE = NodeType(
    kind="target",
    spec=specs.target_spec,
    matches=lambda item: (
        isinstance(item, tuple)
        and len(item) == 2
        and isinstance(item[0], Step)
    ),
)

#: A feature is a (part, feature) pair.
FEATURE_NODE = NodeType(
    kind="feature",
    spec=specs.feature_spec,
    matches=lambda item: (
        isinstance(item, tuple)
        and len(item) == 2
        and isinstance(item[0], WorkPiece)
    ),
)

SECTIONS = (STOCK, PARTS, SETUPS, OPERATIONS)
KINDS = (
    SECTION_NODE,
    PLACEHOLDER_NODE,
    STOCK_NODE,
    GROUP_NODE,
    PART_NODE,
    SETUP_NODE,
    WORKFLOW_NODE,
    STEP_NODE,
    TARGET_NODE,
    FEATURE_NODE,
)


def register_defaults(registry=node_registry) -> None:
    """Declares the shipped sections and kinds on *registry*."""
    for section in SECTIONS:
        registry.register_section(section)
    for node_type in KINDS:
        registry.register(node_type)
