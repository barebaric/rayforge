from __future__ import annotations

import logging
from gettext import gettext as _
from typing import TYPE_CHECKING, Any

from ..core.color import pick_unused_color
from ..core.item import IContentItem
from ..core.setup import Setup
from ..core.step_target import StepTarget
from ..core.undo import (
    ChangePropertyCommand,
    Command,
    DictItemCommand,
)
from ..core.undo.list_cmd import ListItemCommand, ReorderListCommand
from ..core.workflow import Workflow, default_workflow
from ..image.assembler import ItemAssembler
from ..image.structures import SourceLayerInfo

if TYPE_CHECKING:
    from .editor import DocEditor

logger = logging.getLogger(__name__)


class ReplaceWorkflowCommand(Command):
    """Swaps one workflow for another in its parent, keeping its place.

    The dialog converts a workflow to another class and the new
    object takes the old one's position, so the document's run order is
    unchanged. The new workflow carries the same uid, so anything that
    referred to the old one refers to this one afterwards.
    """

    def __init__(
        self,
        old: Workflow,
        new: Workflow,
        name: str | None = None,
    ):
        super().__init__(name)
        self.old = old
        self.new = new
        self.parent = old.parent

    def _swap(self, incoming: Workflow, outgoing: Workflow) -> None:
        """Puts *incoming* where *outgoing* sits, keeping its position."""
        if self.parent is None or outgoing not in self.parent.children:
            return
        children = list(self.parent.children)
        children[children.index(outgoing)] = incoming
        self.parent.set_children(children)

    def execute(self) -> None:
        self._swap(self.new, self.old)

    def undo(self) -> None:
        self._swap(self.old, self.new)


class WorkflowCmd:
    """Handles commands related to workflow manipulation."""

    def __init__(self, editor: DocEditor):
        self._editor = editor

    def create_for_source_layer(
        self,
        setup: Setup,
        source_layer: Any,
        targets: list[IContentItem],
    ) -> Workflow | None:
        """Builds a workflow for one imported source layer.

        The workflow is NOT added to the document; the caller commits
        it undoable. A matching step is always created on the workflow
        so the imported parts have an operation to attach to and the
        reload keeps the configured operation.
        """
        if not isinstance(source_layer, SourceLayerInfo):
            return None
        workflow = default_workflow(source_layer.name)
        workflow.setup_uid = setup.uid
        if source_layer.settings:
            ItemAssembler.apply_settings_to_workflow(
                workflow,
                source_layer.name,
                source_layer.settings,
                name_is_color=source_layer.name_is_color,
                layer_id=source_layer.layer_id,
            )
        else:
            self._editor.step.add_default_steps_for_workflow(workflow, targets)
        if not workflow.steps:
            ItemAssembler.apply_settings_to_workflow(
                workflow,
                source_layer.name,
                {},
                name_is_color=source_layer.name_is_color,
                layer_id=source_layer.layer_id,
            )
        step_targets = [
            StepTarget(target.uid, source_layer.target_scope)
            for target in targets
        ]
        for step in workflow.steps:
            step.set_targets(step_targets)
            # The source layer's color describes the operation, and the
            # operation is the step. It becomes the step's color so the
            # workflow itself stays uncolored, which is the default.
            if source_layer.color and not step.color:
                step.set_color(source_layer.color)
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

    def set_workflow_color(self, workflow: Workflow, color: str | None):
        """Sets a workflow's color, or None to let its steps decide."""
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

    def set_workflow_type(
        self, workflow: Workflow, workflow_cls: type[Workflow]
    ):
        """Gives a workflow another class, undoably.

        The workflow is converted, not rebuilt: its steps, targets,
        color, setup and uid carry over, so only the rules for what runs
        when change. The converted workflow replaces the old one in the
        document, and the replacement is a single undo step.
        """
        if type(workflow) is workflow_cls:
            return
        converted = workflow_cls.from_workflow(workflow)
        # The replacement takes the old steps' place, so it keeps their
        # uids: tree state, an open step dialog and cached keys still
        # name the same step.
        for old_step, new_step in zip(workflow.steps, converted.steps):
            new_step.uid = old_step.uid
        cmd = ReplaceWorkflowCommand(
            old=workflow,
            new=converted,
            name=_("Change workflow type"),
        )
        self._editor.history_manager.execute(cmd)
