"""The tree's model: one :class:`NodeSpec` per visible row.

This module turns a :class:`~rayforge.core.doc.Doc` into the flat list of
rows the tree displays, in order. It imports no GTK, so the whole shape
of the tree can be tested without a display.

The view renders these specs; it does not decide what belongs in the
tree. Anything that changes what is listed belongs here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from gettext import gettext as _
from gettext import ngettext

from ...core.doc import Doc
from ...core.group import Group
from ...core.item import DocItem
from ...core.setup import Setup
from ...core.step import Step
from ...core.stock import StockItem
from ...core.workflow import Workflow
from ...core.workpiece import (
    WorkPiece,
    WorkpieceFeature,
    WorkpieceFeatureKind,
)

_STEP_FALLBACK_ICON = "cut-symbolic"
_GROUP_ICON = "layers-symbolic"
_WORKPIECE_ICON = "model-symbolic"
_STOCK_ICON = "stock-symbolic"
_FEATURE_LABELS = {
    WorkpieceFeatureKind.OUTER_PATHS: _("Outer paths"),
    WorkpieceFeatureKind.INNER_PATHS: _("Inner paths"),
    WorkpieceFeatureKind.OPEN_PATHS: _("Open paths"),
    WorkpieceFeatureKind.FILLS: _("Fills"),
}


@dataclass(frozen=True)
class NodeSpec:
    """One row of a tree.

    ``kind`` names the row type; it also selects the view class
    that draws the row. ``depth`` controls the indent, ``color`` renders
    a colored dot and ``icon`` a symbolic icon; at most one of the two is
    shown. ``detail`` is a dimmed summary. ``subtitle`` is a dimmed second line
    beneath the label. ``eye`` shows a visibility toggle whose state is
    ``on``. ``active`` marks a setup as the document's active setup.
    ``selectable`` allows a row to be selected at all; ``multi_selectable``
    additionally allows it to take part in a multi-row selection, which is
    true for items that exist on the canvas. ``section`` names the
    top-level section a header row controls, and ``add_tooltip`` labels
    its add button.

    ``parent_uid`` scopes a row whose ``uid`` is not unique. A part
    appears once under Parts and once under every step that targets it,
    and all of those rows carry the workpiece uid; the step a part row
    hangs off disambiguates them. Rows that are unique leave it ``None``
    and are identified by ``uid`` alone.
    """

    kind: str
    uid: str
    section: str | None = None
    parent_uid: str | None = None
    depth: int = 0
    label: str = ""
    icon: str | None = None
    color: str | None = None
    detail: str = ""
    subtitle: str = ""
    eye: bool = False
    on: bool = True
    active: bool = False
    disabled: bool = False
    selectable: bool = True
    multi_selectable: bool = False
    selected: bool = False
    has_children: bool = False
    expanded: bool = False
    add_tooltip: str = ""

    @property
    def key(self) -> tuple[str, str, str | None]:
        """The row's identity across rebuilds."""
        return (self.kind, self.uid, self.parent_uid)


def fold_key(spec: NodeSpec) -> str:
    """The key a row's fold decision is stored under.

    A section row's uid is namespaced (``section:stock``) so it cannot
    collide with a model uid, but the model asks about the section by
    name. Both have to use the same key.
    """
    return spec.section if spec.section is not None else spec.uid


def uids_with_target_at(
    uids: list[str],
    target_uid: str,
    before_uid: str | None,
) -> list[str]:
    """*uids* with *target_uid* placed in front of *before_uid*.

    The target leaves its old position first, so moving a target
    forward in the list lands where the user pointed rather than one
    short. An anchor that is not in the list appends, which is what a
    drop below the last target means.
    """
    rest = [uid for uid in uids if uid != target_uid]
    if before_uid is None:
        rest.append(target_uid)
    else:
        index = rest.index(before_uid) if before_uid in rest else len(rest)
        rest.insert(index, target_uid)
    return rest


def is_expanded(
    decisions: Mapping[str, bool],
    spec: NodeSpec,
    default: Callable[[str], bool],
) -> bool:
    """Whether *spec*'s row is unfolded, given the user's decisions.

    ``default`` answers whether a kind starts unfolded. It comes from
    the registry, which is where a node type declares it.
    """
    explicit = decisions.get(fold_key(spec))
    if explicit is not None:
        return explicit
    return default(spec.kind)


class TreeState:
    """The state one walk of the document needs.

    ``default_expanded`` answers whether a row kind starts unfolded,
    which its node type declares. Passing it in keeps this module free
    of the registry, so a declaration can import these data types
    without a cycle.
    """

    def __init__(
        self,
        doc: Doc,
        overrides: Mapping[str, bool],
        selected: Iterable[str],
        default_expanded: Callable[[str], bool] | None = None,
    ):
        self.doc = doc
        self.overrides = overrides
        self.selected = frozenset(selected)
        self.default_expanded = default_expanded or _never_expanded

    def expanded(self, kind: str, uid: str, *, section=None) -> bool:
        """Whether a row is unfolded, falling back to its kind's default."""
        key = section if section is not None else uid
        explicit = self.overrides.get(key)
        if explicit is not None:
            return explicit
        return self.default_expanded(kind)

    def selected_uid(self, uid: str) -> bool:
        return uid in self.selected


def _never_expanded(_kind: str) -> bool:
    """The answer for a walk that was given no registry."""
    return False


# ── Stock ─────────────────────────────────────────────────────────


def stock_spec(stock: StockItem, depth: int, state: TreeState) -> NodeSpec:
    return NodeSpec(
        kind="stock",
        uid=stock.uid,
        depth=depth,
        label=stock.name,
        icon=_STOCK_ICON,
        detail=_thickness_detail(stock),
        eye=True,
        on=stock.visible,
        disabled=not stock.enabled,
        multi_selectable=True,
        selected=state.selected_uid(stock.uid),
    )


def _thickness_detail(stock: StockItem) -> str:
    if stock.thickness is None:
        return ""
    return f"{stock.thickness:.1f} mm"


# ── Parts ─────────────────────────────────────────────────────────


def group_spec(group: Group, depth: int, state: TreeState) -> NodeSpec:
    """The row for one group, with how many parts it holds."""
    members = group.all_workpieces
    owner = group.parent.uid if group.parent is not None else None
    return NodeSpec(
        kind="group",
        uid=group.uid,
        parent_uid=owner,
        depth=depth,
        label=group.name,
        icon=_GROUP_ICON,
        detail=ngettext("{n} part", "{n} parts", len(members)).format(
            n=len(members)
        ),
        eye=True,
        on=group.visible,
        multi_selectable=True,
        selected=state.selected_uid(group.uid),
        has_children=bool(group.children),
        expanded=state.expanded("group", group.uid),
    )


def group_children(group: Group) -> list[DocItem]:
    """The items inside *group*, in order."""
    return list(group.children)


def workpiece_spec(
    workpiece: WorkPiece, depth: int, state: TreeState
) -> NodeSpec:
    """The row for one part, with its size."""
    group = workpiece.parent
    owner = group.uid if isinstance(group, Group) else None
    return NodeSpec(
        kind="workpiece",
        uid=workpiece.uid,
        parent_uid=owner,
        depth=depth,
        label=workpiece.name,
        icon=_WORKPIECE_ICON,
        detail=_size_detail(workpiece),
        eye=True,
        on=workpiece.visible,
        multi_selectable=True,
        selected=state.selected_uid(workpiece.uid),
        has_children=_has_features(workpiece),
        expanded=state.expanded("workpiece", workpiece.uid),
    )


def workpiece_children(
    workpiece: WorkPiece,
) -> list[tuple[WorkPiece, WorkpieceFeature]]:
    """The features detected in *workpiece*, paired with their part.

    A feature row's identity includes the part it was found in, because
    the feature carries no uid of its own.
    """
    return [(workpiece, found) for found in workpiece.detect_features()]


def feature_spec(
    pair: tuple[WorkPiece, WorkpieceFeature],
    depth: int,
    state: TreeState,
) -> NodeSpec:
    """The row for one detected feature, with its count."""
    part, feature = pair
    if feature.kind is WorkpieceFeatureKind.FILLS:
        detail = ngettext("{n} fill", "{n} fills", feature.count).format(
            n=feature.count
        )
    else:
        detail = _("{n} paths").format(n=feature.count)
    return NodeSpec(
        kind="feature",
        uid=f"feature:{part.uid}:{feature.kind.value}",
        parent_uid=part.uid,
        depth=depth,
        label=_FEATURE_LABELS[feature.kind],
        detail=detail,
        selectable=False,
    )


def _has_features(workpiece: WorkPiece) -> bool:
    boundaries = workpiece.boundaries
    if boundaries is not None and not boundaries.is_empty():
        return True
    return bool(workpiece.fills)


def _size_detail(workpiece: WorkPiece) -> str:
    width = workpiece.natural_width_mm
    height = workpiece.natural_height_mm
    if width <= 0 and height <= 0:
        return ""
    return f"{width:.0f} × {height:.0f} mm"


# ── Setups ────────────────────────────────────────────────────────


def setup_spec(setup: Setup, depth: int, state: TreeState) -> NodeSpec:
    count = len(setup.workflows)
    workflows = ngettext("{n} workflow", "{n} workflows", count).format(
        n=count
    )
    mode = _("Rotary") if setup.rotary_enabled else _("Flat")
    if setup.wcs:
        subtitle = _("{mode} · {wcs} · {workflows}").format(
            mode=mode, wcs=setup.wcs, workflows=workflows
        )
    else:
        subtitle = _("{mode} · {workflows}").format(
            mode=mode, workflows=workflows
        )
    return NodeSpec(
        kind="setup",
        uid=setup.uid,
        label=setup.name,
        icon="layer-symbolic",
        subtitle=subtitle,
        active=state.doc.active_setup_uid == setup.uid,
        selected=state.selected_uid(setup.uid),
    )


# ── Operations ────────────────────────────────────────────────────


def workflow_spec(
    workflow: Workflow, depth: int, state: TreeState
) -> NodeSpec:
    """The row for one workflow, with its colour and step summary."""
    return NodeSpec(
        kind="workflow",
        uid=workflow.uid,
        depth=depth,
        label=workflow.name,
        color=workflow.color,
        subtitle=_steps_subtitle(workflow),
        eye=True,
        on=workflow.visible,
        disabled=not workflow.enabled,
        selected=state.selected_uid(workflow.uid),
        has_children=bool(workflow.steps),
        expanded=state.expanded("workflow", workflow.uid),
    )


def workflow_children(workflow: Workflow) -> list[Step]:
    """The steps of *workflow*, in run order."""
    return list(workflow.steps)


_MAX_SUBTITLE_STEPS = 3


def _step_label(step: Step) -> str:
    mode = step.get_operation_mode_short()
    if not mode:
        return step.name
    return _("{name} ({mode})").format(name=step.name, mode=mode)


def _steps_subtitle(workflow: Workflow) -> str:
    if not workflow.steps:
        return _("No steps")
    steps = [step for step in workflow.steps if step.enabled]
    if not steps:
        return _("No enabled steps")
    labels = [_step_label(step) for step in steps]
    if len(labels) <= _MAX_SUBTITLE_STEPS:
        return ", ".join(labels)
    shown = ", ".join(labels[:_MAX_SUBTITLE_STEPS])
    return _("{steps}, … [{n} more]").format(
        steps=shown, n=len(labels) - _MAX_SUBTITLE_STEPS
    )


def step_spec(step: Step, depth: int, state: TreeState) -> NodeSpec:
    """The row for one step, with its color and operation mode icon.

    Only a step's own color is shown. A step without one is drawn like
    its workflow, which is where its toolpath color comes from too, so
    the row does not repeat the workflow's color on every child.
    """
    return NodeSpec(
        kind="step",
        uid=step.uid,
        parent_uid=step.workflow.uid if step.workflow else None,
        depth=depth,
        label=step.name,
        icon=step.ICON or _STEP_FALLBACK_ICON,
        color=step.color,
        eye=True,
        on=step.visible,
        disabled=not step.enabled,
        has_children=bool(step_targets(step, state.doc)),
        expanded=state.expanded("step", step.uid),
    )


def step_children(
    step: Step,
) -> list[tuple[Step, Group | WorkPiece]]:
    """The targets *step* operates on, paired with their step.

    A target row's identity includes its step, because the same part is
    listed under every step that names it.
    """
    doc = step.doc
    if doc is None:
        return []
    return [(step, target) for target in step_targets(step, doc)]


def step_targets(step: Step, doc: Doc) -> list[Group | WorkPiece]:
    """The document items the step operates on, in its own order.

    The uids select targets; a uid that names nothing, or a step that
    operates on no parts, contributes nothing. A target is a part or a
    group of parts, which is why this resolves against the document
    rather than against the workflow's flat part list.

    Which uids a step runs for is the workflow's business: a structure
    that shares one target list keeps it on the workflow, so the step's
    own list is empty there.
    """
    if not step.needs_workpieces:
        return []
    workflow = step.workflow
    uids = workflow.step_target_uids(step) if workflow is not None else []
    targets: list[Group | WorkPiece] = []
    for uid in uids:
        item = doc.find_descendant_by_uid(uid)
        if isinstance(item, (Group, WorkPiece)):
            targets.append(item)
    return targets


def target_spec(
    pair: tuple[Step, Group | WorkPiece],
    depth: int,
    state: TreeState,
) -> NodeSpec:
    """The row for one part or group under *step*.

    A target is one row and never folds out: a group is a single
    assignment, so listing the parts inside it would suggest they can
    be removed one by one when only the group can.
    """
    step, target = pair
    if isinstance(target, Group):
        members = len(target.all_workpieces)
        detail = ngettext("{n} part", "{n} parts", members).format(n=members)
        icon = _GROUP_ICON
    else:
        detail = _target_detail(target)
        icon = _WORKPIECE_ICON
    return NodeSpec(
        kind="target",
        uid=target.uid,
        # A part appears once under Parts and once under every step
        # that targets it, so this row's identity includes its step.
        parent_uid=step.uid,
        depth=depth,
        label=target.name,
        icon=icon,
        detail=detail,
        eye=True,
        on=target.visible,
        multi_selectable=True,
        selected=state.selected_uid(target.uid),
    )


def _target_detail(target: WorkPiece) -> str:
    """What tells one part-target row from its siblings.

    The parts of an imported file are named after their layer, so every
    part in a group can be called CUT. A part inside a group names that
    group instead, which is the name the user sees in the file.
    """
    parent = target.parent
    if isinstance(parent, Group):
        return parent.name
    return ""
