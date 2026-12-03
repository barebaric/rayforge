"""Concrete workflow structures.

All structures keep their steps as direct children of the workflow.
They differ only in how Group/WorkPiece targets are associated with
steps and in which order :meth:`Workflow.execution_plan` visits
targets and steps.

Structures that own an explicit target list derive from
:class:`TargetedWorkflow`; stepwise structures let their steps carry
the targets, so :attr:`Workflow.target_uids` derives them.
"""

from __future__ import annotations

import uuid
from gettext import gettext as _
from typing import TYPE_CHECKING, Any

from .workflow import Workflow
from .workflow_registry import workflow_registry
from .workpiece import WorkPiece

if TYPE_CHECKING:
    from .step import Step


class StepwiseWorkflow(Workflow):
    """Steps in order; each step targets Groups/WorkPieces."""

    TYPELABEL = _("Stepwise")
    DESCRIPTION = _("Steps target an ordered list of groups or parts")
    TYPE_ICON = "layers-symbolic"

    @classmethod
    def conversion_warnings(cls) -> list[str]:
        return []


class TargetedWorkflow(Workflow):
    """A structure whose targets are an ordered list of their own.

    The target list itself is owned here; whether steps also carry
    target UIDs depends on the concrete structure. Partwise structures
    bind every step to the targets it names, so retargeting prunes
    steps that lose their last one. Simple structures share one step
    list, so their steps carry no targets and must never be pruned.
    """

    def __init__(self, name: str):
        super().__init__(name)
        self._target_uids: list[str] = []

    def can_hold_targets(self) -> bool:
        return True

    @property
    def target_uids(self) -> list[str]:
        return list(self._target_uids)

    def set_target_uids(self, uids: list[str]):
        normalized = list(dict.fromkeys(uids))
        if self._target_uids == normalized:
            return
        self._target_uids = normalized
        self._prune_orphaned_steps()
        self.updated.send(self)

    def _prune_orphaned_steps(self):
        """Drops steps that belong to no target of this workflow."""
        if self.SHARED_TARGET_LIST:
            return
        known = set(self._target_uids)
        for step in self.steps:
            if not step.needs_workpieces:
                continue
            if known & set(step.part_target_uids):
                continue
            self.remove_step(step)

    def add_target(self, uid: str):
        if uid in self._target_uids:
            return
        self._target_uids.append(uid)
        self.updated.send(self)

    def remove_target(self, uid: str):
        """Removes a target and the steps that belong to only that target."""
        if uid not in self._target_uids:
            return
        self._target_uids.remove(uid)
        self._prune_orphaned_steps()
        self.updated.send(self)

    def steps_for_target(self, uid: str) -> list[Step]:
        """The steps that run for the given target, in order."""
        return [
            step
            for step in self.steps
            if step.needs_workpieces and uid in step.part_target_uids
        ]

    # ── Steps ─────────────────────────────────────────────────────

    def assign_step_target(self, step: Step, target_uid: str):
        """Sets the target a step runs for, registering it if needed."""
        step.set_part_target_uids([target_uid])
        self.add_target(target_uid)

    # ── Execution ─────────────────────────────────────────────────

    def _geometry_less_steps(self) -> list[Step]:
        """Visible steps that need no workpieces, in child order.

        These run once, before the target runs: they are not bound to
        any target, so target-major execution has no other place for
        them.
        """
        return [
            step
            for step in self.steps
            if step.visible and not step.needs_workpieces
        ]


class PartwiseWorkflow(TargetedWorkflow):
    """Targets in order; each target runs the steps assigned to it."""

    TYPELABEL = _("Partwise")
    DESCRIPTION = _(
        "Targets own their steps; every step runs for all parts of its target"
    )
    TYPE_ICON = "batch-symbolic"

    @classmethod
    def conversion_warnings(cls) -> list[str]:
        return [
            _(
                "Steps are cloned per target; per-step part subsets are "
                "broadened to the whole target."
            ),
            _(
                "Steps that need no parts move ahead of the target runs, "
                "so the overall run order can change."
            ),
        ]

    def add_step(self, step: Step, target_uid: str | None = None):
        """Adds a step, binding it to *target_uid*.

        A step that already names targets keeps them, but each of those
        targets must be registered so the step is not an orphan. Only a
        step without any target falls back to *target_uid* or the first
        target of this workflow.
        """
        if step.needs_workpieces:
            if step.part_target_uids:
                for uid in step.part_target_uids:
                    self.add_target(uid)
            else:
                default = target_uid
                if default is None and self._target_uids:
                    default = self._target_uids[0]
                if default is not None:
                    self.assign_step_target(step, default)
        self.add_child(step)

    @property
    def workpieces(self) -> list[WorkPiece]:
        return list(self.expand_targets(self._target_uids))

    def execution_plan(self) -> list[tuple[Step, tuple[WorkPiece, ...]]]:
        plan: list[tuple[Step, tuple[WorkPiece, ...]]] = [
            (step, ()) for step in self._geometry_less_steps()
        ]
        for target_uid in self._target_uids:
            workpieces = self.target_workpieces(target_uid)
            if not workpieces:
                continue
            for step in self.steps_for_target(target_uid):
                if step.visible:
                    plan.append((step, workpieces))
        return plan

    def _adopt(self, source: Workflow) -> None:
        """Clones every step per target, broadening to full targets.

        Geometry-less steps run once for the whole workflow, so they
        keep their relative order but move ahead of the target runs:
        target-major execution has no other place for them.
        """
        used_uids: set[str] = set()
        for step in source.steps:
            if step.needs_workpieces:
                continue
            clone = step.clone()
            self.add_step(clone)
            used_uids.add(clone.uid)
        for target_uid in source.target_uids:
            self.add_target(target_uid)
            for step in source.steps:
                if not step.needs_workpieces:
                    continue
                if not self._step_covers_target(source, step, target_uid):
                    continue
                clone = step.clone()
                if clone.uid in used_uids:
                    clone.uid = _derived_step_uid(clone.uid, target_uid)
                used_uids.add(clone.uid)
                self.assign_step_target(clone, target_uid)
                self.add_child(clone)

    @staticmethod
    def _step_covers_target(
        source: Workflow, step: Step, target_uid: str
    ) -> bool:
        """Whether *step* runs for at least one part of *target_uid*.

        Steps name their targets directly, so a group target is matched
        by its own uid. A structure that shares one target list runs
        every step for every target, so those steps cover all of them.
        """
        if source.SHARED_TARGET_LIST:
            return True
        step_target_uids = source.step_part_uids(step)
        if target_uid in step_target_uids:
            return True
        if not step_target_uids:
            return False
        step_parts = {
            wp.uid
            for uid in step_target_uids
            for wp in source.target_workpieces(uid)
        }
        target_parts = {wp.uid for wp in source.target_workpieces(target_uid)}
        return bool(step_parts & target_parts)

    def _structure_dict(self) -> dict[str, Any]:
        return {"target_uids": list(self._target_uids)}

    def _load_structure(self, data: dict[str, Any]) -> None:
        self._target_uids = list(data.get("target_uids", []))


class SimpleWorkflow(TargetedWorkflow):
    """One shared ordered target list and one shared ordered step list."""

    TYPELABEL = _("Simple Workflow")
    DESCRIPTION = _("Shared parts and steps")
    TYPE_ICON = "block-symbolic"

    #: Simple structures run every step for every target, so their steps
    #: carry no targets of their own.
    SHARED_TARGET_LIST = True

    @classmethod
    def conversion_warnings(cls) -> list[str]:
        return [_("Every step will run for all parts of every target.")]

    def step_part_uids(self, step: Step) -> list[str]:
        """The shared target list; the step's own list is not used."""
        return self._target_uids

    def add_step(self, step: Step, target_uid: str | None = None):
        if step.needs_workpieces and step.part_target_uids:
            step.set_part_target_uids([])
        self.add_child(step)

    @property
    def workpieces(self) -> list[WorkPiece]:
        return list(self.expand_targets(self._target_uids))

    def _adopt(self, source: Workflow) -> None:
        """Shared targets and steps; steps carry no targets of their own."""
        self.set_target_uids(source.target_uids)
        for step in source.steps:
            clone = step.clone()
            clone.set_part_target_uids([])
            self.add_step(clone)

    def _structure_dict(self) -> dict[str, Any]:
        return {"target_uids": list(self._target_uids)}

    def _load_structure(self, data: dict[str, Any]) -> None:
        self._target_uids = list(data.get("target_uids", []))


class SimpleStepwiseWorkflow(SimpleWorkflow):
    """All targets run through each step before the next step."""

    TYPELABEL = _("Simple Stepwise")
    DESCRIPTION = _("Shared parts and steps, run step by step")
    TYPE_ICON = "layers-symbolic"

    def execution_plan(self) -> list[tuple[Step, tuple[WorkPiece, ...]]]:
        plan: list[tuple[Step, tuple[WorkPiece, ...]]] = []
        workpieces = self.expand_targets(self._target_uids)
        for step in self.steps:
            if not step.visible:
                continue
            if not step.needs_workpieces:
                plan.append((step, ()))
                continue
            if workpieces:
                plan.append((step, workpieces))
        return plan


class SimplePartwiseWorkflow(SimpleWorkflow):
    """Each target runs through all steps before the next target."""

    TYPELABEL = _("Simple Partwise")
    DESCRIPTION = _("Shared parts and steps, run part by part")
    TYPE_ICON = "batch-symbolic"

    def execution_plan(self) -> list[tuple[Step, tuple[WorkPiece, ...]]]:
        plan: list[tuple[Step, tuple[WorkPiece, ...]]] = [
            (step, ()) for step in self._geometry_less_steps()
        ]
        for target_uid in self._target_uids:
            workpieces = self.target_workpieces(target_uid)
            if not workpieces:
                continue
            for step in self.steps:
                if step.visible and step.needs_workpieces:
                    plan.append((step, workpieces))
        return plan


def _derived_step_uid(step_uid: str, target_uid: str) -> str:
    """A deterministic, unique UID for a step cloned onto a target."""
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"workflow-step:{step_uid}:{target_uid}",
        )
    )


#: Every concrete structure, in the order the structure combo lists
#: them. This module owns the registration: importing it is what makes
#: the structures known to the registry, and every entry point that
#: loads a document imports it (``rayforge.core.doc`` does).
BUILTIN_WORKFLOWS = (
    StepwiseWorkflow,
    PartwiseWorkflow,
    SimpleStepwiseWorkflow,
    SimplePartwiseWorkflow,
)

workflow_registry.register(StepwiseWorkflow, is_default=True)
for _workflow_cls in BUILTIN_WORKFLOWS[1:]:
    workflow_registry.register(_workflow_cls)
