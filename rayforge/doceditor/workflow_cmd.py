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
from ..core.workpiece import WorkPiece
from ..image.assembler import ItemAssembler
from ..image.structures import SourceLayerInfo

if TYPE_CHECKING:
    from .editor import DocEditor

logger = logging.getLogger(__name__)


class ReplaceWorkflowCommand(Command):
    """Swaps one workflow for another in its parent, keeping its place.

    The dialog converts a workflow to another structure and the new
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
        self.index = (
            self.parent.children.index(old) if self.parent is not None else 0
        )

    def _swap(self, old: Workflow, new: Workflow) -> None:
        if self.parent is None or new not in self.parent.children:
            return
        children = list(self.parent.children)
        children[children.index(new)] = old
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
        workflow = Workflow(name=source_layer.name)
        workflow.setup_uid = setup.uid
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
            step.set_target_uids(uids)
            # The source layer's color describes the operation, and the
            # operation is the step. It becomes the step's color so the
            # workflow itself stays uncolored, which is the default.
            if source_layer.color and not step.color:
                step.set_color(source_layer.color)
        return workflow

    def set_workflow_targets(self, workflow: Workflow, uids: list[str]):
        """Replaces a workflow's shared target list, undoably.

        Only a structure that owns a target list has one to set; the
        command refuses otherwise rather than writing somewhere nothing
        reads.
        """
        if not workflow.can_hold_targets():
            return
        normalized = list(dict.fromkeys(uids))
        if workflow.target_uids == normalized:
            return
        cmd = ChangePropertyCommand(
            target=workflow,
            property_name="target_uids",
            new_value=normalized,
            setter_method_name="set_target_uids",
            name=_("Change workflow targets"),
            coalesce=False,
        )
        self._editor.history_manager.execute(cmd)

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

    def set_workflow_structure(self, workflow: Workflow, structure_name: str):
        """Gives a workflow another structure, undoably.

        The workflow is converted, not rebuilt: its steps, targets,
        color, setup and uid carry over, so only the rules for what runs
        when change. The converted workflow replaces the old one in the
        document, and the replacement is a single undo step.
        """
        structure = workflow_registry.get(structure_name)
        if structure is None or type(workflow) is structure:
            return
        converted = structure.from_workflow(workflow)
        cmd = ReplaceWorkflowCommand(
            old=workflow,
            new=converted,
            name=_("Change workflow structure"),
        )
        self._editor.history_manager.execute(cmd)
