"""The concrete workflow structures.

Both structures keep their steps as direct children of the workflow, and
every step names the targets it runs for, so one step can run for a
subset of the workflow's work. They differ only in which axis a run
visits first:

``WorkflowByStep``
    Every step runs for all of its parts before the next step starts.

``WorkflowByPart``
    Every step runs for one part before the next part starts. Which one
    is faster depends on the drawing and the machine, not on a rule, so
    the choice is the user's.
"""

from __future__ import annotations

from gettext import gettext as _
from typing import TYPE_CHECKING

from .workflow import Workflow
from .workflow_registry import workflow_registry

if TYPE_CHECKING:
    from .step import Step
    from .workpiece import WorkPiece


class WorkflowByStep(Workflow):
    """Steps in order; each step names the parts it runs for.

    A step's target list is its own business, so one step can cover three
    parts and the next a single one. Targets live on the steps, so
    :attr:`Workflow.target_uids` derives them.
    """

    TYPELABEL = _("By Step")
    DESCRIPTION = _("Steps run in order, each for the parts it names")
    TYPE_ICON = "layers-symbolic"


class WorkflowByPart(Workflow):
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
            and not step.target_uids
        ):
            step.set_target_uids([target_uid])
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

        These run once, before the target runs: they are bound to no
        target, so target-major execution has no other place for them.
        """
        return [
            step
            for step in self.steps
            if step.enabled and not step.needs_workpieces
        ]

    def execution_plan(self) -> list[tuple[Step, tuple[WorkPiece, ...]]]:
        """Target-major, each step limited to the target's parts it covers.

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
        conversion leaves no step without work.
        """
        for step in source.steps:
            clone = step.clone()
            if clone.needs_workpieces and not clone.target_uids:
                clone.set_target_uids(source.target_uids)
            self.add_step(clone)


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
