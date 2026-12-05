"""The tree's model: one :class:`NodeSpec` per visible row.

This module turns a :class:`~rayforge.core.doc.Doc` into the flat list of
rows the tree displays, in order. It imports no GTK, so the whole shape
of the tree can be tested without a display.

The view renders these specs; it does not decide what belongs in the
tree. Anything that changes what is listed belongs here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from gettext import gettext as _
from gettext import ngettext

from ...core.doc import Doc
from ...core.group import Group
from ...core.step import Step
from ...core.stock import StockItem
from ...core.workflow import Workflow
from ...core.workpiece import WorkPiece, WorkpieceFeatureKind

#: Row kinds that a user can fold, and whether they start unfolded.
DEFAULT_EXPANDED = {
    "section": True,
    "group": True,
    "workpiece": False,
    "workflow": True,
    "step": True,
}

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


#: The kinds of row each section lists at its top level.
_SECTION_HOLDS: dict[str, tuple[str, ...]] = {
    "parts": ("part", "group"),
}


def section_holds(section: str | None, kind: str) -> bool:
    """Whether the top-level list of *section* takes *kind*."""
    return kind in _SECTION_HOLDS.get(section or "", ())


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


def is_expanded(decisions: Mapping[str, bool], spec: NodeSpec) -> bool:
    """Whether *spec*'s row is unfolded, given the user's decisions."""
    explicit = decisions.get(fold_key(spec))
    if explicit is not None:
        return explicit
    return DEFAULT_EXPANDED.get(spec.kind, False)


class TreeState:
    """The state one walk of the document needs."""

    def __init__(
        self,
        doc: Doc,
        overrides: Mapping[str, bool],
        selected: Iterable[str],
    ):
        self.doc = doc
        self.overrides = overrides
        self.selected = frozenset(selected)

    def expanded(self, kind: str, uid: str, *, section=None) -> bool:
        key = section if section is not None else uid
        explicit = self.overrides.get(key)
        if explicit is not None:
            return explicit
        return DEFAULT_EXPANDED.get(kind, False)

    def selected_uid(self, uid: str) -> bool:
        return uid in self.selected


def build_rows(
    doc: Doc,
    overrides: Mapping[str, bool] | None = None,
    selected: Iterable[str] = (),
) -> list[NodeSpec]:
    """Every visible row of *doc*, in display order.

    ``overrides`` holds the fold decisions the user made explicitly;
    anything it does not name follows ``DEFAULT_EXPANDED`` for its kind.
    """
    state = TreeState(doc, overrides or {}, selected)
    rows: list[NodeSpec] = []
    rows += _stock_rows(state)
    rows += _parts_rows(state)
    rows += _setup_rows(state)
    rows += _operations_rows(state)
    return rows


def _section_header(
    state: TreeState,
    name: str,
    title: str,
    count: int,
    noun: tuple[str, str],
    tooltip: str,
) -> NodeSpec:
    singular, plural = noun
    return NodeSpec(
        kind="section",
        uid=f"section:{name}",
        section=name,
        label=title,
        subtitle=ngettext(singular, plural, count).format(n=count),
        selectable=False,
        has_children=True,
        expanded=state.expanded("section", name, section=name),
        add_tooltip=tooltip,
    )


def _placeholder(name: str, hint: str) -> NodeSpec:
    return NodeSpec(
        kind="placeholder",
        uid=f"placeholder:{name}",
        label=hint,
        selectable=False,
    )


# ── Stock ─────────────────────────────────────────────────────────


def _stock_rows(state: TreeState) -> list[NodeSpec]:
    items = state.doc.stock_items
    rows = [
        _section_header(
            state,
            "stock",
            _("Stock"),
            len(items),
            ("{n} stock item", "{n} stock items"),
            _("Add stock"),
        )
    ]
    if not state.expanded("section", "stock", section="stock"):
        return rows
    if not items:
        rows.append(_placeholder("stock", _("No stock yet")))
        return rows
    rows += [stock_spec(item, 0, state) for item in items]
    return rows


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


def _parts_rows(state: TreeState) -> list[NodeSpec]:
    items = state.doc.content_items
    rows = [
        _section_header(
            state,
            "parts",
            _("Parts"),
            len(state.doc.all_workpieces),
            ("{n} part", "{n} parts"),
            _("Import parts"),
        )
    ]
    if not state.expanded("section", "parts", section="parts"):
        return rows
    if not items:
        rows.append(_placeholder("parts", _("No parts yet")))
        return rows
    for item in items:
        if isinstance(item, Group):
            rows += group_rows(item, 0, state)
        elif isinstance(item, WorkPiece):
            rows += workpiece_rows(item, 0, state)
    return rows


def group_rows(group: Group, depth: int, state: TreeState) -> list[NodeSpec]:
    members = group.all_workpieces
    owner = group.parent.uid if group.parent is not None else None
    rows = [
        NodeSpec(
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
    ]
    if not state.expanded("group", group.uid):
        return rows
    for member in group.children:
        if isinstance(member, Group):
            rows += group_rows(member, depth + 1, state)
        elif isinstance(member, WorkPiece):
            rows += workpiece_rows(member, depth + 1, state)
    return rows


def workpiece_rows(
    workpiece: WorkPiece, depth: int, state: TreeState
) -> list[NodeSpec]:
    group = workpiece.parent
    owner = group.uid if isinstance(group, Group) else None
    rows = [
        NodeSpec(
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
    ]
    if not state.expanded("workpiece", workpiece.uid):
        return rows
    for feature in workpiece.detect_features():
        if feature.kind is WorkpieceFeatureKind.FILLS:
            detail = ngettext("{n} fill", "{n} fills", feature.count).format(
                n=feature.count
            )
        else:
            detail = _("{n} paths").format(n=feature.count)
        rows.append(
            NodeSpec(
                kind="feature",
                uid=f"feature:{workpiece.uid}:{feature.kind.value}",
                parent_uid=workpiece.uid,
                depth=depth + 1,
                label=_FEATURE_LABELS[feature.kind],
                detail=detail,
                selectable=False,
            )
        )
    return rows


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


def _setup_rows(state: TreeState) -> list[NodeSpec]:
    items = state.doc.setups
    rows = [
        _section_header(
            state,
            "setups",
            _("Setups"),
            len(items),
            ("{n} setup", "{n} setups"),
            _("Add setup"),
        )
    ]
    if not state.expanded("section", "setups", section="setups"):
        return rows
    if not items:
        rows.append(_placeholder("setups", _("No setups yet")))
        return rows
    rows += [setup_spec(item, state) for item in items]
    return rows


def setup_spec(setup, state: TreeState) -> NodeSpec:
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


def _operations_rows(state: TreeState) -> list[NodeSpec]:
    items = state.doc.workflows
    rows = [
        _section_header(
            state,
            "operations",
            _("Operations"),
            len(items),
            ("{n} workflow", "{n} workflows"),
            _("Add workflow"),
        )
    ]
    if not state.expanded("section", "operations", section="operations"):
        return rows
    if not items:
        rows.append(_placeholder("operations", _("No workflows yet")))
        return rows
    for workflow in items:
        rows += workflow_rows(workflow, 0, state)
    return rows


def workflow_rows(
    workflow: Workflow, depth: int, state: TreeState
) -> list[NodeSpec]:
    rows = [
        NodeSpec(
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
    ]
    if not state.expanded("workflow", workflow.uid):
        return rows
    for step in workflow.steps:
        rows += step_rows(step, depth + 1, state)
    return rows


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


def step_rows(step: Step, depth: int, state: TreeState) -> list[NodeSpec]:
    targets = step_targets(step, state.doc)
    rows = [
        NodeSpec(
            kind="step",
            uid=step.uid,
            parent_uid=step.workflow.uid if step.workflow else None,
            depth=depth,
            label=step.name,
            icon=step.ICON or _STEP_FALLBACK_ICON,
            eye=True,
            on=step.visible,
            disabled=not step.enabled,
            has_children=bool(targets),
            expanded=state.expanded("step", step.uid),
        )
    ]
    if not state.expanded("step", step.uid):
        return rows
    rows += [target_spec(step, target, depth + 1, state) for target in targets]
    return rows


def step_targets(step: Step, doc: Doc) -> list[Group | WorkPiece]:
    """The document items the step operates on, in its own order.

    The uids select targets; a uid that names nothing, or a step that
    operates on no parts, contributes nothing. A target is a part or a
    group of parts, which is why this resolves against the document
    rather than against the workflow's flat part list.
    """
    if not step.needs_workpieces:
        return []
    targets: list[Group | WorkPiece] = []
    for uid in step.target_uids:
        item = doc.find_descendant_by_uid(uid)
        if isinstance(item, (Group, WorkPiece)):
            targets.append(item)
    return targets


def target_spec(
    step: Step,
    target: Group | WorkPiece,
    depth: int,
    state: TreeState,
) -> NodeSpec:
    """The row for one part or group under *step*.

    A target is one row and never folds out: a group is a single
    assignment, so listing the parts inside it would suggest they can
    be removed one by one when only the group can.
    """
    if isinstance(target, Group):
        members = len(target.all_workpieces)
        detail = ngettext("{n} part", "{n} parts", members).format(n=members)
        icon = _GROUP_ICON
    else:
        detail = ""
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
