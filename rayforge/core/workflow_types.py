"""Concrete workflow structures.

All structures keep their steps as direct children of the workflow.
They differ only in how Group/WorkPiece targets are associated with
steps and in which order :meth:`Workflow.execution_plan` visits
targets and steps.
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


class PartwiseWorkflow(Workflow):
    """Targets in order; each target owns its step list."""

    TYPELABEL = _("Partwise")
    DESCRIPTION = _(
        "Targets own their steps; every step runs for all parts of its target"
    )
    TYPE_ICON = "batch-symbolic"
    has_targets = True

    @classmethod
    def conversion_warnings(cls) -> list[str]:
        return [
            _(
                "Steps are cloned per target; per-step part subsets are "
                "broadened to the whole target."
            )
        ]

    def __init__(self, name: str):
        super().__init__(name)
        self.target_uids: list[str] = []

    # ── Targets ───────────────────────────────────────────────────

    def set_target_uids(self, uids: list[str]):
        normalized = list(dict.fromkeys(uids))
        if self.target_uids == normalized:
            return
        self.target_uids = normalized
        self.updated.send(self)

    def add_target(self, uid: str):
        if uid in self.target_uids:
            return
        self.target_uids.append(uid)
        self.updated.send(self)

    def remove_target(self, uid: str):
        """Removes a target together with the steps on it."""
        if uid not in self.target_uids:
            return
        self.target_uids.remove(uid)
        for step in self.steps_for_target(uid):
            self.remove_step(step)

    def steps_for_target(self, uid: str) -> list[Step]:
        """The steps that belong to the given target, in order."""
        return [step for step in self.steps if step.part_target_uids == [uid]]

    # ── Steps ─────────────────────────────────────────────────────

    def add_step(self, step: Step, target_uid: str | None = None):
        if step.needs_workpieces:
            target_uid = target_uid or (
                self.target_uids[0] if self.target_uids else None
            )
            if target_uid is not None:
                step.set_part_target_uids([target_uid])
                self.add_target(target_uid)
            else:
                step.set_part_target_uids([])
        self.add_child(step)

    # ── Execution ─────────────────────────────────────────────────

    @property
    def workpieces(self) -> list[WorkPiece]:
        return list(self.expand_targets(self.target_uids))

    def execution_plan(self) -> list[tuple[Step, tuple[WorkPiece, ...]]]:
        plan: list[tuple[Step, tuple[WorkPiece, ...]]] = []
        for step in self.steps:
            if step.visible and not step.needs_workpieces:
                plan.append((step, ()))
        for target_uid in self.target_uids:
            workpieces = self.target_workpieces(target_uid)
            if not workpieces:
                continue
            for step in self.steps:
                if not step.visible or not step.needs_workpieces:
                    continue
                if step.part_target_uids != [target_uid]:
                    continue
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
        for target_uid in source.ordered_target_uids():
            self.add_target(target_uid)
            part_uids = [wp.uid for wp in source.target_workpieces(target_uid)]
            for step in source.steps:
                if not step.needs_workpieces:
                    continue
                if not set(step.part_target_uids) & set(part_uids):
                    continue
                clone = step.clone()
                if clone.uid in used_uids:
                    clone.uid = _derived_step_uid(clone.uid, target_uid)
                used_uids.add(clone.uid)
                clone.set_part_target_uids([target_uid])
                self.add_step(clone, target_uid)

    def _structure_dict(self) -> dict[str, Any]:
        return {"target_uids": list(self.target_uids)}

    def _load_structure(self, data: dict[str, Any]) -> None:
        self.target_uids = list(data.get("target_uids", []))


class SimpleWorkflow(Workflow):
    """One shared ordered target list and one shared ordered step list."""

    TYPELABEL = _("Simple Workflow")
    DESCRIPTION = _("Shared parts and steps")
    TYPE_ICON = "block-symbolic"
    has_targets = True

    @classmethod
    def conversion_warnings(cls) -> list[str]:
        return [_("Every step will run for all parts of every target.")]

    def __init__(self, name: str):
        super().__init__(name)
        self.target_uids: list[str] = []

    # ── Targets ───────────────────────────────────────────────────

    def set_target_uids(self, uids: list[str]):
        normalized = list(dict.fromkeys(uids))
        if self.target_uids == normalized:
            return
        self.target_uids = normalized
        self.updated.send(self)

    def add_target(self, uid: str):
        if uid in self.target_uids:
            return
        self.target_uids.append(uid)
        self.updated.send(self)

    def remove_target(self, uid: str):
        if uid not in self.target_uids:
            return
        self.target_uids.remove(uid)
        self.updated.send(self)

    # ── Steps ─────────────────────────────────────────────────────

    def add_step(self, step: Step, target_uid: str | None = None):
        self.add_child(step)

    @property
    def workpieces(self) -> list[WorkPiece]:
        return list(self.expand_targets(self.target_uids))

    def _adopt(self, source: Workflow) -> None:
        """Shared targets and steps; steps carry no targets of their own."""
        self.set_target_uids(source.ordered_target_uids())
        for step in source.steps:
            clone = step.clone()
            clone.set_part_target_uids([])
            self.add_step(clone)

    def _structure_dict(self) -> dict[str, Any]:
        return {"target_uids": list(self.target_uids)}

    def _load_structure(self, data: dict[str, Any]) -> None:
        self.target_uids = list(data.get("target_uids", []))


class SimpleStepwiseWorkflow(SimpleWorkflow):
    """All targets run through each step before the next step."""

    TYPELABEL = _("Simple Stepwise")
    DESCRIPTION = _("Shared parts and steps, run step by step")
    TYPE_ICON = "layers-symbolic"

    def execution_plan(self) -> list[tuple[Step, tuple[WorkPiece, ...]]]:
        plan: list[tuple[Step, tuple[WorkPiece, ...]]] = []
        workpieces = self.expand_targets(self.target_uids)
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
        plan: list[tuple[Step, tuple[WorkPiece, ...]]] = []
        for step in self.steps:
            if step.visible and not step.needs_workpieces:
                plan.append((step, ()))
        for target_uid in self.target_uids:
            workpieces = self.target_workpieces(target_uid)
            if not workpieces:
                continue
            for step in self.steps:
                if not step.visible or not step.needs_workpieces:
                    continue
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
