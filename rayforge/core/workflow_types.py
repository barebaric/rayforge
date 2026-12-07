"""The concrete workflow structures.

All structures keep their steps as direct children of the workflow, and
every step names the targets it runs for, so one step can run for a
subset of the workflow's work. They differ only in which axis a run
visits first:

``WorkflowByStep``
    Every step runs for all of its parts before the next step starts.

``WorkflowByPart``
    Every step runs for one part before the next part starts. Which one
    is faster depends on the drawing and the machine, not on a rule, so
    the choice is the user's.

Structures that own an explicit target list derive from
:class:`TargetedWorkflow`; :class:`WorkflowByStep` lets its steps carry
the targets, so :attr:`Workflow.target_uids` derives them.
"""

from __future__ import annotations

from gettext import gettext as _
from typing import TYPE_CHECKING, Any

from .workflow import Workflow
from .workflow_registry import workflow_registry
from .workpiece import WorkPiece

if TYPE_CHECKING:
    from .step import Step


class WorkflowByStep(Workflow):
    """Steps in order; each step names the parts it runs for.

    A step's target list is its own business, so one step can cover three
    parts and the next a single one. Targets live on the steps, so
    :attr:`Workflow.target_uids` derives them.
    """

    TYPELABEL = _("By Step")
    DESCRIPTION = _("Steps run in order, each for the parts it names")
    TYPE_ICON = "layers-symbolic"


class TargetedWorkflow(Workflow):
    """A structure whose targets are an ordered list of their own.

    The target list itself lives here. Whether a step also carries
    targets depends on the concrete structure: an advanced structure
    binds every step to the targets it names, so retargeting prunes
    steps that lose their last one, while a simple structure shares one
    step list and must never prune.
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
            if known & set(step.target_uids):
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
            if step.needs_workpieces and uid in step.target_uids
        ]

    # ── Steps ─────────────────────────────────────────────────────

    def assign_step_target(self, step: Step, target_uid: str):
        """Sets the target a step runs for, registering it if needed."""
        step.set_target_uids([target_uid])
        self.add_target(target_uid)

    # ── Execution ─────────────────────────────────────────────────

    def _geometry_less_steps(self) -> list[Step]:
        """Enabled steps that need no parts, in child order.

        These run once, before the target runs: they are bound to no
        target, so target-major execution has no other place for them.
        """
        return [
            step
            for step in self.steps
            if step.enabled and not step.needs_workpieces
        ]


class WorkflowByPart(TargetedWorkflow):
    """Targets in order; each target runs the steps assigned to it.

    Every step names the targets it runs for, so a step can be limited to
    one part. A target's run consists of the steps that name it, and a
    step runs for the parts of that target it actually covers: a step
    naming two groups runs for the one part both hold when the target is
    that part, not for the target's other parts.
    """

    TYPELABEL = _("By Part")
    DESCRIPTION = _("Parts run in order; each runs the steps that name it")
    TYPE_ICON = "batch-symbolic"

    @classmethod
    def conversion_warnings(cls) -> list[str]:
        return [
            _(
                "Steps are cloned per target, so a step naming several "
                "targets becomes one step per target."
            ),
            _(
                "Steps that need no parts move ahead of the target runs, "
                "so the overall run order can change."
            ),
        ]

    def add_step(self, step: Step, target_uid: str | None = None):
        """Adds a step, registering the targets it names.

        A step that already names targets keeps them, but each of those
        targets must be registered so the step is not an orphan. A step
        without any target runs for *target_uid*, or for every target of
        this workflow, or for every part in the document when the
        workflow has none yet: a first step is never born with nothing to
        do.
        """
        if step.needs_workpieces:
            if step.target_uids:
                for uid in step.target_uids:
                    self.add_target(uid)
            elif target_uid is not None:
                self.assign_step_target(step, target_uid)
            else:
                uids = list(self._target_uids)
                if not uids and self.doc is not None:
                    uids = [wp.uid for wp in self.doc.all_workpieces]
                if uids:
                    step.set_target_uids(uids)
                    for uid in uids:
                        self.add_target(uid)
        self.add_child(step)

    @property
    def workpieces(self) -> list[WorkPiece]:
        return list(self.expand_targets(self._target_uids))

    def execution_plan(self) -> list[tuple[Step, tuple[WorkPiece, ...]]]:
        """Target-major, each step limited to the target's parts it covers.

        A step naming a group runs for the parts of that group the
        current target holds, so a step that names several groups does
        not drag one target's parts into another target's run. A target
        a step names that the target list does not hold still runs,
        after the ones it does: retargeting must not make a step vanish.
        """
        plan: list[tuple[Step, tuple[WorkPiece, ...]]] = [
            (step, ()) for step in self._geometry_less_steps()
        ]
        for target_uid in self._targets_in_run_order():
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

    def _targets_in_run_order(self) -> list[str]:
        """The listed targets, then any a step names that is not listed."""
        targets = list(self._target_uids)
        for step in self.steps:
            for uid in self.step_target_uids(step):
                if uid not in targets:
                    targets.append(uid)
        return targets

    def _adopt(self, source: Workflow) -> None:
        """Copies every step, registering the targets it names.

        A part-less step runs once for the whole workflow, so it keeps
        its relative order but moves ahead of the target runs:
        target-major execution has no other place for them. A step that
        names several targets stays one step, because it already runs
        for the right parts of each.
        """
        for step in source.steps:
            if not step.needs_workpieces:
                self.add_step(step.clone())
        for target_uid in source.target_uids:
            self.add_target(target_uid)
        for step in source.steps:
            if not step.needs_workpieces:
                continue
            clone = step.clone()
            if not clone.target_uids:
                clone.set_target_uids(list(source.target_uids))
            self.add_step(clone)

    def _structure_dict(self) -> dict[str, Any]:
        return {"target_uids": list(self._target_uids)}

    def _load_structure(self, data: dict[str, Any]) -> None:
        self._target_uids = list(data.get("target_uids", []))


def default_workflow(name: str) -> Workflow:
    """A new workflow of the default structure.

    This lives here rather than on the Workflow class because the
    structures derive from that class: naming the default requires
    knowing them, and only this module does.
    """
    structure = workflow_registry.default()
    return structure(name) if structure is not None else Workflow(name)


#: Every concrete structure, in the order the structure chooser lists
#: them. Both are equally expressive; only the order differs.
BUILTIN_WORKFLOWS = (
    WorkflowByStep,
    WorkflowByPart,
)

#: A new document's structure. It is the per-step one because a step
#: that names its own targets is what the app has always done, and
#: because it is the order the pipeline already generates.
DEFAULT_WORKFLOW = WorkflowByStep

workflow_registry.register(DEFAULT_WORKFLOW, is_default=True)
for _workflow_cls in BUILTIN_WORKFLOWS:
    if _workflow_cls is not DEFAULT_WORKFLOW:
        workflow_registry.register(_workflow_cls)
