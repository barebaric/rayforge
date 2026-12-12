"""
Defines the workflow classes, which hold an ordered sequence of Steps.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable
from copy import deepcopy
from gettext import gettext as _
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

from blinker import Signal

from .color import (
    COLOR_PALETTE,
    normalize_color,
    pick_contrasting_color,
)
from .group import Group
from .import_spec import RunOrder
from .item import DocItem, VisibleMixin
from .step import Step
from .step_target import StepTarget, merge_targets
from .workflow_registry import workflow_registry
from .workpiece import WorkPiece

if TYPE_CHECKING:
    from .setup import Setup

logger = logging.getLogger(__name__)

# For generic type hinting in add_child
T = TypeVar("T", bound="DocItem")


def _source_layers(part: WorkPiece) -> tuple[str, ...]:
    """Every source layer a part's geometry came from."""
    segment = part.source_segment
    return segment.all_layer_ids if segment is not None else ()


class Workflow(DocItem, VisibleMixin, ABC):
    """
    An ordered sequence of Steps that defines a manufacturing process.

    A document holds its workflows in run order. A Workflow carries the
    operation-level concerns of the parts it runs for: its color (used
    to identify it across the UI), its visibility on the canvas, its
    enabled flag for the generated job, and post processors applied to
    its merged machine-space toolpath. Its parts are the union of the
    parts assigned to its steps. It automatically bubbles signals from
    its child steps.

    The class is abstract: :class:`WorkflowByStep` and
    :class:`WorkflowByPart` differ only in the order a run visits steps
    and targets.
    """

    DEFAULT_COLOR = COLOR_PALETTE[0]
    #: The label a run-order chooser shows, a sentence saying how the
    #: class runs its work, and the icon the tree draws for it.
    TYPELABEL = ""
    DESCRIPTION = ""
    TYPE_ICON = ""
    #: The import run order this class performs, when it has one.
    RUN_ORDER: ClassVar[RunOrder | None] = None

    def __init__(self, name: str):
        """
        Initializes the Workflow.

        Args:
            name: The user-facing name for the work plan.
        """
        super().__init__(name=name)
        self.per_step_transformer_changed = Signal()
        #: The color of this workflow's toolpaths, or None when its steps
        #: are colored instead. A new workflow starts uncolored so the
        #: per-step colors are what a user sees first.
        self.color: str | None = None
        # The setup whose machine configuration this workflow uses.
        self.setup_uid: str | None = None
        self.enabled: bool = True
        # Workflow-level post processors, applied to the workflow's
        # merged toolpath in machine space (see the machine-transform
        # stage). Serialized transformer dicts, resolved via the
        # transformer registry like step-level transformers.
        self.post_processors_dicts: list[dict[str, Any]] = []
        self.post_processor_changed = Signal()

        # Forward compatibility: store unknown attributes
        self.extra: dict[str, Any] = {}

    def to_dict(self) -> dict:
        """Serializes the workflow and its children to a dictionary."""
        result = {
            "uid": self.uid,
            "type": "workflow",
            "name": self.name,
            "color": self.color,
            "setup_uid": self.setup_uid,
            "visible": self.visible,
            "enabled": self.enabled,
            "post_processors_dicts": self.post_processors_dicts,
            "children": [child.to_dict() for child in self.children],
        }
        result["workflow_type"] = type(self).__name__
        result.update(self.extra)
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Workflow:
        """Deserializes a dictionary into the workflow class it names.

        ``workflow_type`` names a registered class. A type this build
        does not know is kept in ``extra`` so a save writes it back
        unchanged, and the workflow runs step by step so the document
        still does its work.
        """
        if cls is Workflow:
            type_name = data.get("workflow_type")
            target = workflow_registry.get(type_name) if type_name else None
            if target is None and type_name:
                logger.warning(
                    "Unknown workflow_type %r, keeping it for a later save",
                    type_name,
                )
                target = _UnknownWorkflow
            if target is None:
                raise ValueError("Workflow data has no workflow_type")
            return target.from_dict(data)

        known_keys = {
            "uid",
            "type",
            "name",
            "matrix",
            "color",
            "setup_uid",
            "visible",
            "enabled",
            "post_processors_dicts",
            "children",
            "workflow_type",
            "target_uids",
        }
        extra = {k: v for k, v in data.items() if k not in known_keys}

        workflow = cls(name=data.get("name", "Workflow"))
        workflow.uid = data["uid"]
        workflow.color = normalize_color(data.get("color"))
        workflow.setup_uid = data.get("setup_uid")
        workflow.visible = data.get("visible", True)
        workflow.enabled = data.get("enabled", True)
        workflow.post_processors_dicts = list(
            data.get("post_processors_dicts", [])
        )
        # A type this build does not know is preserved so a save keeps
        # it, which is what lets an addon's class round-trip.
        if data.get("workflow_type") not in (None, cls.__name__):
            extra["workflow_type"] = data["workflow_type"]
        workflow.extra = extra

        steps = [
            Step.from_dict(d)
            for d in data.get("children", [])
            if d.get("type") == "step"
        ]
        workflow.set_children(steps)
        return workflow

    def set_color(self, color: str | None):
        """Sets this workflow's color, or None to use its steps' colors."""
        normalized = normalize_color(color)
        if self.color == normalized:
            return
        self.color = normalized
        self.updated.send(self)

    def set_enabled(self, enabled: bool):
        if self.enabled == enabled:
            return
        self.enabled = enabled
        self.updated.send(self)

    def set_setup_uid(self, uid: str | None):
        """Sets the setup this workflow uses."""
        if self.setup_uid == uid:
            return
        self.setup_uid = uid
        self.updated.send(self)

    def set_post_processors_dicts(
        self, post_processors_dicts: list[dict[str, Any]]
    ):
        if self.post_processors_dicts == post_processors_dicts:
            return
        self.post_processors_dicts = list(post_processors_dicts)
        self.post_processor_changed.send(self)
        self.updated.send(self)

    @property
    def steps(self) -> list[Step]:
        """Returns a list of all child items that are Steps."""
        return [child for child in self.children if isinstance(child, Step)]

    @property
    def setup(self) -> Setup | None:
        """Returns the setup this workflow references, if any."""
        doc = self.doc
        if doc is None or not self.setup_uid:
            return None
        for setup in doc.setups:
            if setup.uid == self.setup_uid:
                return setup
        return None

    @property
    def workpieces(self) -> list[WorkPiece]:
        """The parts this workflow's steps cover, in step order.

        A group target contributes the parts inside it that the target's
        scope selects, so the list follows what the steps actually run.
        """
        workpieces: list[WorkPiece] = []
        for step in self.steps:
            workpieces.extend(self.step_workpieces(step))
        return list(dict.fromkeys(workpieces))

    def expand_target(self, target: StepTarget) -> list[WorkPiece]:
        """The parts one target covers, a group included.

        A target without a scope covers every part inside it. A scoped
        target keeps only the parts whose source coverage matches one of
        its layer ids. A uid that names nothing is skipped, which is what
        a target that a delete left behind looks like.
        """
        doc = self.doc
        if doc is None:
            return []
        item = doc.find_descendant_by_uid(target.uid)
        if isinstance(item, Group):
            parts = item.all_workpieces
        elif isinstance(item, WorkPiece):
            parts = [item]
        else:
            return []
        if target.source_layer_ids:
            parts = [
                part for part in parts if target.covers(_source_layers(part))
            ]
        return list(parts)

    def expand_targets(self, uids: Iterable[str]) -> list[WorkPiece]:
        """The parts the given target uids cover, in uid order.

        Kept for callers that only know uids. A scoped target must use
        :meth:`expand_target` so its scope is applied.
        """
        workpieces: list[WorkPiece] = []
        for uid in uids:
            workpieces.extend(self.expand_target(StepTarget(uid)))
        return list(dict.fromkeys(workpieces))

    @property
    def targets(self) -> list[StepTarget]:
        """Every target the steps name, merged by uid and in step order."""
        return merge_targets(
            target for step in self.steps for target in step.targets
        )

    @property
    def target_uids(self) -> list[str]:
        """Every target the workflow's steps name, in step order."""
        return list(
            dict.fromkeys(
                uid for step in self.steps for uid in step.target_uids
            )
        )

    def set_target_uids(self, uids: list[str]):
        """Distributes *uids* over the steps that need parts.

        The targets live on the steps, so setting them means writing
        them to every step that runs for parts.
        """
        for step in self.steps:
            if step.needs_workpieces:
                step.set_target_uids(uids)

    def add_target(self, target: StepTarget | str):
        """Adds a target to every step that needs parts."""
        if isinstance(target, str):
            target = StepTarget(target)
        for step in self.steps:
            if step.needs_workpieces:
                step.add_target(target)

    def remove_target(self, uid: str):
        """Removes a target from every step that names it."""
        for step in self.steps:
            if uid in step.target_uids:
                step.remove_target(uid)

    def resolve_target(self, uid: str) -> DocItem | None:
        """The document item a target uid names, if it still exists."""
        doc = self.doc
        if doc is None:
            return None
        return doc.find_descendant_by_uid(uid)

    def target_workpieces(self, target: StepTarget | str) -> list[WorkPiece]:
        """The parts one target covers, a group included."""
        if isinstance(target, str):
            return self.expand_target(StepTarget(target))
        return self.expand_target(target)

    def step_workpieces(self, step: Step) -> list[WorkPiece]:
        """The parts *step* covers, its targets and scopes expanded."""
        workpieces: list[WorkPiece] = []
        for target in step.targets:
            workpieces.extend(self.expand_target(target))
        return list(dict.fromkeys(workpieces))

    def covers_workpiece(self, uid: str) -> bool:
        """Whether any step of this workflow runs the given part.

        A part named individually and a part inside a targeted group
        are both covered, which a raw ``target_uids`` check would
        miss for the group case.
        """
        return any(
            uid in {wp.uid for wp in self.step_workpieces(step)}
            for step in self.steps
        )

    @abstractmethod
    def execution_plan(self) -> list[tuple[Step, tuple[WorkPiece, ...]]]:
        """The ordered (step, parts) runs this workflow performs."""
        raise NotImplementedError

    def has_runnable_steps(self) -> bool:
        """Whether the workflow produces at least one run.

        A step with parts runs when at least one of its targets still
        resolves, which is what the execution plans test. Checking the
        steps directly avoids expanding every group for what is asked
        on every UI refresh and pipeline build.
        """
        return any(
            step.enabled
            and (not step.needs_workpieces or self.step_workpieces(step))
            for step in self.steps
        )

    @classmethod
    def conversion_warnings(cls) -> list[str]:
        """What converting another workflow class to this one would change."""
        return []

    @classmethod
    def from_workflow(cls, source: Workflow) -> Workflow:
        """Builds a workflow of this class from *source*.

        The shared configuration is copied and the target class adopts
        the source's targets and steps through :meth:`_adopt`. The
        source is left untouched, so a caller can swap the result in as
        one undoable step.
        """
        converted = cls(source.name)
        converted.uid = source.uid
        converted.matrix = deepcopy(source.matrix)
        converted.color = source.color
        converted.setup_uid = source.setup_uid
        converted.visible = source.visible
        converted.enabled = source.enabled
        converted.post_processors_dicts = list(source.post_processors_dicts)
        converted.extra = dict(source.extra)
        # The type is a fact about the class, not an extra setting. A
        # name kept for an unknown type must not survive a conversion,
        # or the converted workflow would load as the unknown type
        # again.
        converted.extra.pop("workflow_type", None)
        converted._adopt(source)
        return converted

    def _adopt(self, source: Workflow) -> None:
        """Copies *source*'s steps, each clone keeping its own targets."""
        for step in source.steps:
            self.add_step(step.clone())

    def __iter__(self):
        """Allows iteration over the work steps."""
        return iter(self.steps)

    def _on_per_step_transformer_changed(self, step: Step):
        """
        Handles changes to per-step transformers from a child step and
        bubbles the signal up.
        """
        self.per_step_transformer_changed.send(self)

    def add_child(self, child: T, index: int | None = None) -> T:
        if isinstance(child, Step):
            child.per_step_transformer_changed.connect(
                self._on_per_step_transformer_changed
            )
        super().add_child(child, index)
        return child

    def remove_child(self, child: DocItem):
        if isinstance(child, Step):
            child.per_step_transformer_changed.disconnect(
                self._on_per_step_transformer_changed
            )
        super().remove_child(child)

    def add_children(
        self, children_to_add: Iterable[DocItem], index: int | None = None
    ):
        children = list(children_to_add)
        for child in children:
            if isinstance(child, Step):
                child.per_step_transformer_changed.connect(
                    self._on_per_step_transformer_changed
                )
        super().add_children(children, index)

    def remove_children(self, children_to_remove: Iterable[DocItem]):
        children = list(children_to_remove)
        for child in children:
            if isinstance(child, Step) and child in self.children:
                child.per_step_transformer_changed.disconnect(
                    self._on_per_step_transformer_changed
                )
        super().remove_children(children)

    def set_children(self, new_children: Iterable[DocItem]):
        old_steps = self.steps
        for step in old_steps:
            step.per_step_transformer_changed.disconnect(
                self._on_per_step_transformer_changed
            )

        new_steps = [c for c in new_children if isinstance(c, Step)]
        for step in new_steps:
            step.per_step_transformer_changed.connect(
                self._on_per_step_transformer_changed
            )

        super().set_children(new_children)
        self.color_uncolored_steps()

    def color_uncolored_steps(self):
        """Gives every step without a color one, all distinct.

        Steps are added in bulk by import and by loading a document,
        which does not go through :meth:`add_step`. Coloring here covers
        that path, and doing it after the whole list lands means sibling
        steps are compared against each other rather than against the
        palette order alone.

        A document that already colors its steps is left alone: a step
        with a color was chosen, not defaulted.
        """
        uncolored = [
            step
            for step in self.steps
            if step.needs_workpieces and not step.color
        ]
        if not uncolored:
            return
        doc = self.doc
        used = (
            {step.color for step in doc.steps if step.color} if doc else set()
        )
        for step in uncolored:
            step.color = pick_contrasting_color(used)
            used.add(step.color)

    def add_step(self, step: Step):
        """Adds a step to the end of the work plan.

        The targets it should run for are the workflow's own, groups
        included: inheriting the parts a group covers would turn one
        group assignment into a list of individual targets. A workflow
        that has no targets yet adopts every part in the document, so a
        first step is never born with nothing to do.
        """
        if step.needs_workpieces and not step.targets:
            uids = self.target_uids
            if not uids and self.doc is not None:
                uids = [wp.uid for wp in self.doc.all_workpieces]
            step.set_targets(StepTarget(uid) for uid in uids)
        self._color_step(step)
        self.add_child(step)

    def _color_step(self, step: Step):
        """Gives a new step a color of its own, if it has none.

        Steps are colored by default and workflows are not, so telling
        two operations apart works without any setup.

        A workflow that is not in a document yet leaves the step
        uncolored: it cannot see the other workflows an import creates,
        so anything it picked would collide with theirs. The document
        colors those steps once they are all attached.
        """
        if step.color:
            return
        doc = self.doc
        if doc is None:
            return
        used = {other.color for other in doc.steps if other.color}
        step.set_color(pick_contrasting_color(used))

    def remove_step(self, step: Step):
        """Removes a step from the work plan."""
        self.remove_child(step)

    def set_steps(self, steps: list[Step]):
        """Replaces the entire list of steps with a new one."""
        self.set_children(steps)

    def has_steps(self) -> bool:
        """Checks if the work plan contains any steps."""
        return len(self.steps) > 0


class WorkflowByStep(Workflow):
    """Steps in order; each step names the parts it runs for.

    A step's target list is its own business, so one step can cover three
    parts and the next a single one. Targets live on the steps, so
    :attr:`Workflow.target_uids` derives them.
    """

    TYPELABEL = _("Step by Step")
    DESCRIPTION = _("Steps run in order, each for the parts it names")
    TYPE_ICON = "layers-symbolic"
    RUN_ORDER = RunOrder.LAYER_BY_LAYER

    @classmethod
    def conversion_warnings(cls) -> list[str]:
        return [
            _(
                "Each part's steps are regrouped, so the overall run "
                "order can change."
            ),
        ]

    def execution_plan(self) -> list[tuple[Step, tuple[WorkPiece, ...]]]:
        """The ordered (step, parts) runs, one whole step after another."""
        plan: list[tuple[Step, tuple[WorkPiece, ...]]] = []
        for step in self.steps:
            if not step.enabled:
                continue
            if not step.needs_workpieces:
                plan.append((step, ()))
                continue
            workpieces = self.step_workpieces(step)
            if workpieces:
                plan.append((step, tuple(workpieces)))
        return plan


class _UnknownWorkflow(WorkflowByStep):
    """A workflow whose serialized class this build does not know.

    It runs step by step so the document still does its work. The
    original ``workflow_type`` stays in ``extra`` and a save writes it
    back unchanged, so opening the file in the build that knows the
    class restores it.
    """

    TYPELABEL = _("Unknown")
    DESCRIPTION = _(
        "This build does not know this workflow's type; it runs step by step"
    )
    TYPE_ICON = "dialog-warning-symbolic"


class WorkflowByPart(Workflow):
    """Targets in order; each target runs the steps assigned to it.

    Every step names the targets it runs for, so a step can be limited to
    one part. A target's run consists of the steps that name it, and a
    step runs for the parts of that target it actually covers: a step
    naming two groups runs for the one part both hold when the target is
    that part, not for the target's other parts.
    """

    TYPELABEL = _("Part by Part")
    DESCRIPTION = _("Each part runs its steps before the next part starts")
    TYPE_ICON = "batch-symbolic"
    RUN_ORDER = RunOrder.PART_BY_PART

    @classmethod
    def conversion_warnings(cls) -> list[str]:
        return [
            _(
                "Steps that need no parts move ahead of the target runs, "
                "so the overall run order can change."
            ),
        ]

    def add_step(self, step: Step, target_uid: str | None = None):
        """Adds a step, binding it to *target_uid* when it names none.

        A step that already names targets keeps them. A step without any
        target runs for *target_uid*, or for every target the workflow
        already has, or for every part in the document when it has none
        yet: a first step is never born with nothing to do.
        """
        if (
            target_uid is not None
            and step.needs_workpieces
            and not step.targets
        ):
            step.set_targets([StepTarget(target_uid)])
        super().add_step(step)

    def steps_for_target(self, uid: str) -> list[Step]:
        """The steps that run for the given target, in order."""
        return [
            step
            for step in self.steps
            if step.needs_workpieces and uid in step.target_uids
        ]

    def _geometry_less_steps(self) -> list[Step]:
        """Enabled steps that need no parts, in child order.

        These run once, before the parts: they are bound to no part, so
        a workflow that finishes each part in turn has no other place for
        them.
        """
        return [
            step
            for step in self.steps
            if step.enabled and not step.needs_workpieces
        ]

    def execution_plan(self) -> list[tuple[Step, tuple[WorkPiece, ...]]]:
        """Each target in turn; each step limited to the parts it covers.

        Targets enter the run in the order the steps first name them. A
        step naming a group runs for the parts of that group the current
        target holds, so a step that names several groups does not drag
        one target's parts into another target's run.
        """
        plan: list[tuple[Step, tuple[WorkPiece, ...]]] = [
            (step, ()) for step in self._geometry_less_steps()
        ]
        for target_uid in self.target_uids:
            target_parts = self.target_workpieces(target_uid)
            if not target_parts:
                continue
            covered = {part.uid for part in target_parts}
            for step in self.steps_for_target(target_uid):
                if not step.enabled:
                    continue
                parts = tuple(
                    part
                    for part in self.step_workpieces(step)
                    if part.uid in covered
                )
                if parts:
                    plan.append((step, parts))
        return plan

    def _adopt(self, source: Workflow) -> None:
        """Copies every step, keeping the targets it names.

        A step that names no targets adopts the source's, so a
        conversion leaves no step without work. The target objects are
        copied so their source-layer scopes survive the conversion.
        """
        for step in source.steps:
            clone = step.clone()
            if clone.needs_workpieces and not clone.targets:
                clone.set_targets(source.targets)
            self.add_step(clone)


def default_workflow(name: str) -> Workflow:
    """A new workflow of the default class.

    This lives here rather than on the Workflow class because the
    concrete classes derive from that class: naming the default requires
    knowing them, and only this module does.
    """
    workflow_cls = workflow_registry.default()
    return (
        workflow_cls(name)
        if workflow_cls is not None
        else WorkflowByStep(name)
    )


#: Every concrete workflow class, in the order the run-order chooser
#: lists them. Both are equally expressive; only the order differs.
BUILTIN_WORKFLOWS = (
    WorkflowByStep,
    WorkflowByPart,
)

#: A new document's workflow class. It is the per-step one because a
#: step that names its own targets is what the app has always done, and
#: because it is the order the pipeline already generates.
DEFAULT_WORKFLOW = WorkflowByStep

workflow_registry.register(DEFAULT_WORKFLOW, is_default=True)
for _workflow_cls in BUILTIN_WORKFLOWS:
    if _workflow_cls is not DEFAULT_WORKFLOW:
        workflow_registry.register(_workflow_cls)
