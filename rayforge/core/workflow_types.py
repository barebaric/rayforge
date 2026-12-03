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

    Steps that need workpieces belong to a target: their
    ``part_target_uids`` names the targets they run for. A step may
    name several targets, in which case it runs once per target.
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
            )
        ]

    def add_step(self, step: Step, target_uid: str | None = None):
        """Adds a step, assigning it to *target_uid* or the first target.

        Targets the caller already set are kept; only a step without
        any is assigned. That keeps ``add_step`` a pure insertion for
        callers that configure targets first.
        """
        if step.needs_workpieces and not step.part_target_uids:
            default = self._target_uids[0] if self._target_uids else None
            if target_uid is not None:
                self.assign_step_target(step, target_uid)
            elif default is not None:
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
        """Clones every step per target, broadening to full targets."""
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
        by its own uid. Steps from a structure that shares one target
        list name no targets; those cover every target.
        """
        if target_uid in step.part_target_uids:
            return True
        if step.part_target_uids:
            step_parts = {
                wp.uid
                for uid in step.part_target_uids
                for wp in source.target_workpieces(uid)
            }
        else:
            step_parts = set()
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

    @classmethod
    def conversion_warnings(cls) -> list[str]:
        return [_("Every step will run for all parts of every target.")]

    def add_step(self, step: Step, target_uid: str | None = None):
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


# Registered below their definitions: the document deserializer resolves
# ``workflow_type`` through this registry, so every concrete structure
# must be registered once the module has loaded.
workflow_registry.register(StepwiseWorkflow)
workflow_registry.register(PartwiseWorkflow)
workflow_registry.register(SimpleStepwiseWorkflow)
workflow_registry.register(SimplePartwiseWorkflow)
