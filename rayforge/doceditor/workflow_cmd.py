from __future__ import annotations

import logging
from gettext import gettext as _
from typing import TYPE_CHECKING, Any

from ..core.color import pick_unused_color
from ..core.setup import Setup
from ..core.undo import (
    ChangePropertyCommand,
    Command,
    DictItemCommand,
)
from ..core.undo.list_cmd import ListItemCommand, ReorderListCommand
from ..core.workflow import Workflow
from ..core.workflow_registry import workflow_registry
from ..core.workflow_types import StepwiseWorkflow
from ..core.workpiece import WorkPiece
from ..image.assembler import ItemAssembler
from ..image.structures import SourceLayerInfo

if TYPE_CHECKING:
    from .editor import DocEditor

logger = logging.getLogger(__name__)


class ReplaceWorkflowCommand(Command):
    """Replaces a workflow with a converted instance, undoably."""

    def __init__(
        self,
        doc,
        old_workflow: Workflow,
        new_workflow: Workflow,
        on_change_callback=None,
    ):
        super().__init__(
            name=_("Convert workflow"), on_change_callback=on_change_callback
        )
        self.doc = doc
        self.old_workflow = old_workflow
        self.new_workflow = new_workflow

    def _replace(self, old: Workflow, new: Workflow) -> None:
        children = [
            new if child is old else child for child in self.doc.children
        ]
        self.doc.set_children(children)

    def execute(self) -> None:
        self._replace(self.old_workflow, self.new_workflow)
        if self.on_change_callback:
            self.on_change_callback()

    def undo(self) -> None:
        self._replace(self.new_workflow, self.old_workflow)
        if self.on_change_callback:
            self.on_change_callback()


class SetWorkflowTargetsCommand(Command):
    """Sets a workflow's ordered target list, undoably.

    Retargeting a partwise workflow also drops the steps that lose
    their last target, so the step list is part of the same change:
    undo must restore both, otherwise the steps are gone for good.
    """

    def __init__(
        self,
        workflow,
        new_targets: list[str],
        on_change_callback=None,
        name: str | None = None,
    ):
        super().__init__(name, on_change_callback)
        self.workflow = workflow
        self.new_targets = list(new_targets)
        self.old_targets = list(workflow.target_uids)
        self.old_steps = list(workflow.steps)

    def _set_targets(self, targets: list[str], steps: list) -> None:
        self.workflow.set_children(steps)
        self.workflow.set_target_uids(targets)

    def execute(self) -> None:
        self.workflow.set_target_uids(self.new_targets)
        if self.on_change_callback:
            self.on_change_callback()

    def undo(self) -> None:
        self._set_targets(self.old_targets, self.old_steps)
        if self.on_change_callback:
            self.on_change_callback()


class WorkflowCmd:
    """Handles commands related to workflow manipulation."""

    def __init__(self, editor: DocEditor):
        self._editor = editor

    def create_for_source_layer(
        self,
        setup: Setup,
        source_layer: Any,
        workpieces: list[WorkPiece],
    ) -> Workflow | None:
        """Builds a workflow for one imported source layer.

        The workflow is NOT added to the document; the caller commits
        it undoable. A matching step is always created on the workflow
        so the imported parts have an operation to attach to and the
        reload keeps the configured operation.
        """
        if not isinstance(source_layer, SourceLayerInfo):
            return None
        workflow = StepwiseWorkflow(name=source_layer.name)
        workflow.setup_uid = setup.uid
        if source_layer.color:
            workflow.set_color(source_layer.color)
        if source_layer.settings:
            ItemAssembler.apply_settings_to_workflow(
                workflow, source_layer.name, source_layer.settings
            )
        else:
            self._editor.step.add_default_steps_for_workflow(
                workflow, workpieces
            )
        if not workflow.steps:
            ItemAssembler.apply_settings_to_workflow(
                workflow, source_layer.name, {}
            )
        uids = [wp.uid for wp in workpieces]
        for step in workflow.steps:
            step.set_workpiece_uids(uids)
        return workflow

    def add_workflow(self, setup: Setup, workflow: Workflow):
        """Adds a workflow using *setup* with an undoable command."""
        if workflow.setup_uid is None:
            workflow.setup_uid = setup.uid
        cmd = ListItemCommand(
            owner_obj=self._editor.doc,
            item=workflow,
            undo_command="remove_child",
            redo_command="add_child",
            name=_("Add workflow '{name}'").format(name=workflow.name),
        )
        self._editor.history_manager.execute(cmd)

    def delete_workflow(self, workflow: Workflow):
        """Deletes a workflow with an undoable command."""
        parent = workflow.parent
        if parent is None:
            return
        cmd = ListItemCommand(
            owner_obj=parent,
            item=workflow,
            undo_command="add_child",
            redo_command="remove_child",
            name=_("Remove workflow '{name}'").format(name=workflow.name),
        )
        self._editor.history_manager.execute(cmd)

    def reorder_workflows(self, new_order: list[Workflow]):
        """Reorders the document's workflows with an undoable command."""
        cmd = ReorderListCommand(
            target_obj=self._editor.doc,
            list_property_name="workflows",
            new_list=new_order,
            setter_method_name="reorder_workflows",
            name=_("Reorder workflows"),
        )
        self._editor.history_manager.execute(cmd)

    def set_workflow_setup(self, workflow: Workflow, setup: Setup):
        """Points a workflow at a setup with an undoable command."""
        if setup.uid == workflow.setup_uid:
            return
        cmd = ChangePropertyCommand(
            target=workflow,
            property_name="setup_uid",
            new_value=setup.uid,
            setter_method_name="set_setup_uid",
            name=_("Change workflow setup"),
        )
        self._editor.history_manager.execute(cmd)

    def rename_workflow(self, workflow: Workflow, new_name: str):
        """Renames a workflow with an undoable command."""
        if new_name == workflow.name:
            return
        cmd = ChangePropertyCommand(
            target=workflow,
            property_name="name",
            new_value=new_name,
            name=_("Rename workflow"),
        )
        self._editor.history_manager.execute(cmd)

    def set_workflow_color(self, workflow: Workflow, color: str):
        """Sets a workflow's color with an undoable command."""
        if color == workflow.color:
            return
        cmd = ChangePropertyCommand(
            target=workflow,
            property_name="color",
            new_value=color,
            setter_method_name="set_color",
            name=_("Change workflow color"),
        )
        self._editor.history_manager.execute(cmd)

    def set_workflow_enabled(self, workflow: Workflow, enabled: bool):
        """Sets a workflow's enabled flag with an undoable command."""
        if enabled == workflow.enabled:
            return
        cmd = ChangePropertyCommand(
            target=workflow,
            property_name="enabled",
            new_value=enabled,
            setter_method_name="set_enabled",
            on_change_callback=self._editor.pipeline.invalidate_job_output,
            name=_("Toggle workflow"),
        )
        self._editor.history_manager.execute(cmd)

    def add_target(self, workflow: Workflow, target_uid: str):
        """Adds a Group/WorkPiece target to a workflow, undoably."""
        if target_uid in workflow.target_uids:
            return
        if workflow.can_hold_targets():
            cmd = SetWorkflowTargetsCommand(
                workflow,
                [*workflow.target_uids, target_uid],
                on_change_callback=(
                    self._editor.pipeline.invalidate_job_output
                ),
                name=_("Add workflow target"),
            )
            self._editor.history_manager.execute(cmd)
            return
        with self._editor.doc.history_manager.transaction(
            _("Assign part to workflow")
        ):
            for step in workflow.steps:
                if not step.needs_workpieces:
                    continue
                if target_uid in step.part_target_uids:
                    continue
                self._editor.step.set_step_workpieces(
                    step, [*step.part_target_uids, target_uid]
                )

    def remove_target(self, workflow: Workflow, target_uid: str):
        """Removes a Group/WorkPiece target from a workflow, undoably."""
        if target_uid not in workflow.target_uids:
            return
        if workflow.can_hold_targets():
            cmd = SetWorkflowTargetsCommand(
                workflow,
                [uid for uid in workflow.target_uids if uid != target_uid],
                on_change_callback=(
                    self._editor.pipeline.invalidate_job_output
                ),
                name=_("Remove workflow target"),
            )
            self._editor.history_manager.execute(cmd)
            return
        with self._editor.doc.history_manager.transaction(
            _("Remove target from workflow")
        ):
            for step in workflow.steps:
                if target_uid not in step.part_target_uids:
                    continue
                self._editor.step.set_step_workpieces(
                    step,
                    [
                        uid
                        for uid in step.part_target_uids
                        if uid != target_uid
                    ],
                )

    def drop_target_from_workflows(
        self, doc, item_uids: set[str], transaction
    ):
        """Removes deleted item UIDs from every workflow target list.

        A dangling target UID resolves to nothing, so the tree hides the
        row while the stale UID survives in the document. Dropping it
        here keeps the saved file consistent with what the user sees.
        """
        for workflow in doc.workflows:
            if not workflow.can_hold_targets():
                continue
            remaining = [
                uid for uid in workflow.target_uids if uid not in item_uids
            ]
            if remaining == workflow.target_uids:
                continue
            self.retarget_workflow(workflow, remaining, transaction)

    def retarget_workflow(
        self, workflow: Workflow, target_uids: list[str], transaction=None
    ):
        """Sets a workflow's ordered target list, undoably.

        When *transaction* is given the command joins that transaction
        instead of being committed on its own.
        """
        cmd = SetWorkflowTargetsCommand(
            workflow,
            target_uids,
            name=_("Update workflow targets"),
        )
        if transaction is None:
            self._editor.history_manager.execute(cmd)
            return
        transaction.execute(cmd)

    def convert_workflow(self, workflow: Workflow, target_type: str):
        """Converts a workflow to another structure, undoably."""
        if type(workflow).__name__ == target_type:
            return
        target_cls = workflow_registry.get(target_type)
        if target_cls is None:
            raise ValueError(f"Unsupported workflow type: {target_type}")
        new_workflow = target_cls.from_workflow(workflow)
        command = ReplaceWorkflowCommand(
            self._editor.doc,
            workflow,
            new_workflow,
            on_change_callback=self._editor.pipeline.invalidate_job_output,
        )
        self._editor.history_manager.execute(command)

    def set_workflow_post_processors(
        self, workflow: Workflow, post_processors_dicts: list[dict]
    ):
        """Sets a workflow's post processors with an undoable command."""
        cmd = ChangePropertyCommand(
            target=workflow,
            property_name="post_processors_dicts",
            new_value=list(post_processors_dicts),
            setter_method_name="set_post_processors_dicts",
            name=_("Change workflow post processors"),
        )
        self._editor.history_manager.execute(cmd)

    def set_workflow_post_processor_param(
        self,
        target_dict: dict,
        key: str,
        new_value: Any,
        name: str,
    ):
        """Sets one parameter of a workflow post processor dict,
        undoable."""
        if isinstance(new_value, float):
            old_value = target_dict.get(key)
            if (
                isinstance(old_value, (int, float))
                and abs(new_value - old_value) < 1e-6
            ):
                return
        elif new_value == target_dict.get(key):
            return
        cmd = DictItemCommand(
            target_dict=target_dict,
            key=key,
            new_value=new_value,
            name=name,
        )
        self._editor.history_manager.execute(cmd)

    def next_unused_color(self) -> str:
        """Picks a palette color no workflow in the document uses."""
        used = {workflow.color for workflow in self._editor.doc.workflows}
        return pick_unused_color(used)
