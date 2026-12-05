"""
Defines the Workflow class, which holds an ordered sequence of Steps.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, TypeVar

from blinker import Signal

from .color import (
    COLOR_PALETTE,
    normalize_color,
    pick_contrasting_color,
)
from .group import Group
from .item import DocItem, VisibleMixin
from .step import Step
from .workpiece import WorkPiece

if TYPE_CHECKING:
    from .setup import Setup

logger = logging.getLogger(__name__)

# For generic type hinting in add_child
T = TypeVar("T", bound="DocItem")


class Workflow(DocItem, VisibleMixin):
    """
    An ordered sequence of Steps that defines a manufacturing process.

    A document holds its workflows in run order. A Workflow carries the
    operation-level concerns of the parts it runs for: its color (used
    to identify it across the UI), its visibility on the canvas, its
    enabled flag for the generated job, and post processors applied to
    its merged machine-space toolpath. Its parts are the union of the
    parts assigned to its steps. It automatically bubbles signals from
    its child steps.
    """

    DEFAULT_COLOR = COLOR_PALETTE[0]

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
        result.update(self.extra)
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Workflow:
        """Deserializes a dictionary into a Workflow instance."""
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

        A group target contributes every part inside it, so the list is
        the same whether the user assigned the group or its parts.
        """
        uids = dict.fromkeys(
            uid for step in self.steps for uid in step.target_uids
        )
        return self.expand_targets(uids)

    def expand_targets(self, uids: Iterable[str]) -> list[WorkPiece]:
        """The parts the given target uids cover, in uid order.

        A uid that names nothing is skipped, which is what a target
        that a delete left behind looks like. A group standing for the
        same parts as an individual uid yields each part once.
        """
        doc = self.doc
        if doc is None:
            return []
        workpieces: list[WorkPiece] = []
        for uid in uids:
            item = doc.find_descendant_by_uid(uid)
            if isinstance(item, Group):
                workpieces.extend(item.all_workpieces)
            elif isinstance(item, WorkPiece):
                workpieces.append(item)
        return list(dict.fromkeys(workpieces))

    @property
    def target_uids(self) -> list[str]:
        """Every target the workflow's steps name, in step order."""
        return list(
            dict.fromkeys(
                uid for step in self.steps for uid in step.target_uids
            )
        )

    def can_hold_targets(self) -> bool:
        """Whether this structure stores its targets on the workflow.

        A plain workflow keeps targets on its steps, so assigning one
        here would put it where nothing reads it.
        """
        return False

    def set_target_uids(self, uids: list[str]):
        """The workflow's own target list, when it has one."""
        raise NotImplementedError(
            f"{type(self).__name__} keeps targets on its steps"
        )

    def add_target(self, uid: str):
        """Appends a target to the workflow's own list."""
        raise NotImplementedError(
            f"{type(self).__name__} keeps targets on its steps"
        )

    def remove_target(self, uid: str):
        """Removes a target from the workflow's own list."""
        raise NotImplementedError(
            f"{type(self).__name__} keeps targets on its steps"
        )

    def resolve_target(self, uid: str) -> DocItem | None:
        """The document item a target uid names, if it still exists."""
        doc = self.doc
        if doc is None:
            return None
        return doc.find_descendant_by_uid(uid)

    def target_workpieces(self, uid: str) -> list[WorkPiece]:
        """The parts one target covers, a group included."""
        return self.expand_targets([uid])

    def step_workpieces(self, step: Step) -> list[WorkPiece]:
        """The parts *step* covers, its group targets expanded."""
        return self.expand_targets(step.target_uids)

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

    def has_runnable_steps(self) -> bool:
        """Whether an enabled step targets at least one part."""
        return any(
            step.enabled
            and (not step.needs_workpieces or self.step_workpieces(step))
            for step in self.steps
        )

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

        A new step defaults to every target the workflow already runs
        for, groups included: inheriting the parts a group covers would
        turn one group assignment into a list of individual targets. A
        workflow without steps yet defaults to every part in the
        document.
        """
        if step.needs_workpieces and not step.target_uids:
            uids = self.target_uids
            if not uids and self.doc is not None:
                uids = [wp.uid for wp in self.doc.all_workpieces]
            step.set_target_uids(uids)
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
