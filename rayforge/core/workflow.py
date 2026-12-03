"""
Defines the Workflow base and its execution-plan contract.

A document holds concrete workflow structures (stepwise, partwise, or a
simple flat variant). All of them keep their steps as direct children
so step ownership, signals, and the rest of the document model stay
stable. Concrete classes only differ in how targets and steps are
associated and in which order :meth:`Workflow.execution_plan` visits
them.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from copy import deepcopy
from gettext import gettext as _
from typing import TYPE_CHECKING, Any, TypeVar

from blinker import Signal
from raygeo.geo import Matrix

from .color import COLOR_PALETTE
from .group import Group
from .item import DocItem, VisibleMixin
from .step import Step
from .workflow_registry import workflow_registry
from .workpiece import WorkPiece

if TYPE_CHECKING:
    from .setup import Setup

logger = logging.getLogger(__name__)

# For generic type hinting in add_child
T = TypeVar("T", bound="DocItem")


class Workflow(DocItem, VisibleMixin):
    """
    Common state and default stepwise behavior for a workflow.

    A document holds its workflows in run order. A Workflow carries the
    operation-level concerns of the parts it runs for: its color (used
    to identify it across the UI), its visibility on the canvas, its
    enabled flag for the generated job, and post processors applied to
    its merged machine-space toolpath. Its parts are the union of the
    parts its steps target. It automatically bubbles signals from its
    child steps.

    The base class behaves as a stepwise workflow; concrete structures
    live in :mod:`rayforge.core.workflow_types`.
    """

    DEFAULT_COLOR = COLOR_PALETTE[0]

    #: Whether the structure keeps one shared target list instead of
    #: storing targets on each step. Structures that set this run every
    #: step for every target, so their steps never carry targets.
    SHARED_TARGET_LIST = False

    #: The user-facing name of this workflow structure.
    TYPELABEL = _("Stepwise")

    #: A short explanation of how the structure orders parts and steps.
    DESCRIPTION = _("Steps target an ordered list of groups or parts")

    #: The icon that identifies this workflow structure in the tree.
    TYPE_ICON = "layers-symbolic"

    def __init__(self, name: str):
        """
        Initializes the Workflow.

        Args:
            name: The user-facing name for the work plan.
        """
        super().__init__(name=name)
        self.per_step_transformer_changed = Signal()
        self.color: str = self.DEFAULT_COLOR
        # The setup whose machine configuration this workflow uses.
        self.setup_uid: str | None = None
        self.enabled: bool = True
        # Workflow-level post processors, applied to the workflow's
        # merged toolpath in machine space (see the machine-transform
        # stage). Serialized transformer dicts, resolved via the
        # transformer registry like step-level transformers.
        self.post_processors_dicts: list[dict[str, Any]] = []
        self.post_processor_changed = Signal()

        # The serialized discriminator when this build loaded a type it
        # does not know, so re-saving does not rewrite the document.
        self._original_workflow_type: str | None = None

        # Forward compatibility: store unknown attributes
        self.extra: dict[str, Any] = {}

    # ── Serialization ─────────────────────────────────────────────

    def to_dict(self) -> dict:
        """Serializes the workflow and its direct step children."""
        result = {
            "uid": self.uid,
            "type": "workflow",
            "workflow_type": (
                self._original_workflow_type
                if self._original_workflow_type is not None
                else type(self).__name__
            ),
            "name": self.name,
            "matrix": self.matrix.to_list(),
            "color": self.color,
            "setup_uid": self.setup_uid,
            "visible": self.visible,
            "enabled": self.enabled,
            "post_processors_dicts": self.post_processors_dicts,
            "children": [child.to_dict() for child in self.children],
        }
        result.update(self._structure_dict())
        result.update(self.extra)
        return result

    def _structure_dict(self) -> dict[str, Any]:
        """Subclass-specific serialized structure fields."""
        return {}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Workflow:
        """Deserializes a workflow, dispatching to its concrete class.

        A ``workflow_type`` this build does not know (a newer version or
        a missing addon) loads as the stepwise default, but keeps the
        original discriminator so re-saving preserves the document.
        """
        if cls is Workflow:
            type_name = data.get("workflow_type", "")
            target_cls = workflow_registry.get(type_name)
            if target_cls is None:
                target_cls = workflow_registry.default()
                if target_cls is None:
                    raise RuntimeError(
                        "No workflow structure is registered; load "
                        "rayforge.core.workflow_types before a document"
                    )
                logger.warning(
                    "Unknown workflow type %r; loading %r as %s",
                    type_name,
                    data.get("name"),
                    target_cls.__name__,
                )
            if target_cls is not cls:
                return target_cls.from_dict(data)

        known_keys = {
            "uid",
            "type",
            "workflow_type",
            "name",
            "matrix",
            "color",
            "setup_uid",
            "visible",
            "enabled",
            "post_processors_dicts",
            "children",
            "target_uids",
        }
        extra = {k: v for k, v in data.items() if k not in known_keys}

        workflow = cls(name=data.get("name", "Workflow"))
        type_name = data.get("workflow_type", "")
        if type_name and workflow_registry.get(type_name) is None:
            workflow._original_workflow_type = type_name
        workflow.uid = data["uid"]
        workflow.matrix = Matrix.from_list(data["matrix"])
        workflow.color = data.get("color", cls.DEFAULT_COLOR)
        workflow.setup_uid = data.get("setup_uid")
        workflow.visible = data.get("visible", True)
        workflow.enabled = data.get("enabled", True)
        workflow.post_processors_dicts = list(
            data.get("post_processors_dicts", [])
        )
        workflow.extra = extra
        workflow._load_structure(data)

        steps = [
            Step.from_dict(d)
            for d in data.get("children", [])
            if d.get("type") == "step"
        ]
        workflow.set_children(steps)
        return workflow

    def _load_structure(self, data: dict[str, Any]) -> None:
        """Subclass-specific structure loading."""

    # ── Common setters ────────────────────────────────────────────

    def set_color(self, color: str):
        if self.color == color:
            return
        self.color = color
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

    # ── Steps ─────────────────────────────────────────────────────

    @property
    def steps(self) -> list[Step]:
        """Returns the workflow's direct step children in order."""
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

    def add_step(self, step: Step):
        """Adds a step, defaulting its targets for the structure."""
        if step.needs_workpieces and not step.part_target_uids:
            step.set_part_target_uids(self._default_step_targets())
        self.add_child(step)

    def _default_step_targets(self) -> list[str]:
        """The target UIDs a new step should get by default."""
        targets: list[str] = []
        seen: set[str] = set()
        for step in self.steps:
            for uid in step.part_target_uids:
                if uid not in seen:
                    seen.add(uid)
                    targets.append(uid)
        if targets:
            return targets
        doc = self.doc
        if doc is None:
            return []
        return [wp.uid for wp in doc.all_workpieces]

    def remove_step(self, step: Step):
        self.remove_child(step)

    def set_steps(self, steps: list[Step]):
        self.set_children(steps)

    def has_steps(self) -> bool:
        return len(self.steps) > 0

    # ── Targets ───────────────────────────────────────────────────

    def resolve_target(self, uid: str) -> Group | WorkPiece | None:
        """Resolves a target UID to its Group or WorkPiece."""
        doc = self.doc
        if doc is None:
            return None
        item = doc.find_descendant_by_uid(uid)
        if isinstance(item, (Group, WorkPiece)):
            return item
        return None

    def target_workpieces(self, uid: str) -> tuple[WorkPiece, ...]:
        """The workpieces a target UID stands for."""
        item = self.resolve_target(uid)
        if isinstance(item, Group):
            return tuple(item.all_workpieces)
        if isinstance(item, WorkPiece):
            return (item,)
        return ()

    def step_part_uids(self, step: Step) -> list[str]:
        """The target UIDs *step* runs for in this structure.

        Stepwise structures store the targets on the step itself. A
        structure with one shared target list overrides this, because
        its steps carry no targets of their own.
        """
        return step.part_target_uids

    def step_workpieces(self, step: Step) -> tuple[WorkPiece, ...]:
        """The parts *step* operates on, with group targets expanded.

        This is the one place callers should ask what a step runs for:
        a step names Groups or WorkPieces directly, so reading its
        ``part_target_uids`` without expansion misses group targets.
        Structures that share one target list answer through
        :meth:`step_part_uids` instead of the step's own list.
        """
        return self.expand_targets(self.step_part_uids(step))

    def expand_targets(self, uids: Iterable[str]) -> tuple[WorkPiece, ...]:
        """Expands target UIDs, deduplicating by first occurrence."""
        seen: set[str] = set()
        result: list[WorkPiece] = []
        for uid in uids:
            for wp in self.target_workpieces(uid):
                if wp.uid in seen:
                    continue
                seen.add(wp.uid)
                result.append(wp)
        return tuple(result)

    @classmethod
    def conversion_warnings(cls) -> list[str]:
        """Warnings shown before converting another structure to this one."""
        return []

    def can_hold_targets(self) -> bool:
        """Whether targets are this workflow's own ordered list.

        Stepwise structures store targets on their steps instead, so a
        workflow-level target edit has to reach every step.
        """
        return False

    def set_target_uids(self, uids: list[str]):
        """Distributes *uids* over the steps that need workpieces."""
        for step in self.steps:
            if step.needs_workpieces:
                step.set_part_target_uids(uids)

    @property
    def target_uids(self) -> list[str]:
        """The workflow's targets in execution order.

        Structures that own a target list override this; the default
        derives the targets from the steps' own target lists.
        """
        result: list[str] = []
        seen: set[str] = set()
        for step in self.steps:
            for uid in step.part_target_uids:
                if uid not in seen:
                    seen.add(uid)
                    result.append(uid)
        return result

    @classmethod
    def from_workflow(cls, source: Workflow) -> Workflow:
        """Builds a new workflow of this structure from *source*.

        Copies the shared workflow configuration and lets the target
        structure adopt the source's ordered targets and cloned steps
        through :meth:`_adopt`. The source is left untouched.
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
        converted._adopt(source)
        return converted

    def _adopt(self, source: Workflow) -> None:
        """Copies *source*'s steps, giving them the source's targets.

        A source with a shared target list stores no targets on its
        steps, so every clone inherits that list. Otherwise each clone
        keeps the targets it already had.
        """
        shared = source.target_uids if source.SHARED_TARGET_LIST else []
        for step in source.steps:
            clone = step.clone()
            if shared and clone.needs_workpieces:
                clone.set_part_target_uids(shared)
            self.add_step(clone)

    # ── Execution contract ────────────────────────────────────────

    @property
    def workpieces(self) -> list[WorkPiece]:
        """The parts this workflow operates on, in execution order."""
        return list(self.expand_targets(self.target_uids))

    def execution_plan(self) -> list[tuple[Step, tuple[WorkPiece, ...]]]:
        """The ordered (step, workpieces) runs for this workflow.

        The default implementation is the stepwise structure. Concrete
        subclasses override this with their own target/step association.
        """
        plan: list[tuple[Step, tuple[WorkPiece, ...]]] = []
        for step in self.steps:
            if not step.visible:
                continue
            if not step.needs_workpieces:
                plan.append((step, ()))
                continue
            workpieces = self.expand_targets(self.step_part_uids(step))
            if workpieces:
                plan.append((step, workpieces))
        return plan

    def has_runnable_steps(self) -> bool:
        """Whether the workflow produces at least one run."""
        return bool(self.execution_plan())

    def __iter__(self):
        return iter(self.steps)

    # ── Targets ───────────────────────────────────────────────────

    def add_target(self, uid: str):
        """Adds a target to every step that needs workpieces."""
        for step in self.steps:
            if not step.needs_workpieces:
                continue
            if uid in step.part_target_uids:
                continue
            step.set_part_target_uids([*step.part_target_uids, uid])

    def remove_target(self, uid: str):
        """Removes a target from every step that targets it."""
        for step in self.steps:
            if uid in step.part_target_uids:
                step.set_part_target_uids(
                    [u for u in step.part_target_uids if u != uid]
                )

    # ── Signal wiring for direct step children ────────────────────

    def _on_per_step_transformer_changed(self, step: Step):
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

        new_children_list = list(new_children)
        new_steps = [c for c in new_children_list if isinstance(c, Step)]
        for step in new_steps:
            step.per_step_transformer_changed.connect(
                self._on_per_step_transformer_changed
            )

        super().set_children(new_children_list)
