"""Property provider for a selected workflow."""

from typing import TYPE_CHECKING

from gi.repository import Gtk

from ....core.item import DocItem
from ....core.workflow import Workflow
from ..workflow_step_list import WorkflowStepList
from .base import PropertyProvider

if TYPE_CHECKING:
    from ....doceditor.editor import DocEditor


class WorkflowPropertyProvider(PropertyProvider):
    """Edits a workflow's steps."""

    priority = 10

    def can_handle(self, items: list[DocItem]) -> bool:
        return len(items) == 1 and isinstance(items[0], Workflow)

    def create_widgets(self) -> list[Gtk.Widget]:
        self.step_list_holder = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.steps_row = Gtk.ListBoxRow()
        self.steps_row.set_child(self.step_list_holder)

        self._step_list: WorkflowStepList | None = None
        self._step_list_workflow: Workflow | None = None

        return [self.steps_row]

    def update_widgets(self, editor: "DocEditor", items: list[DocItem]):
        self.editor = editor
        self.items = items
        workflow = items[0]
        assert isinstance(workflow, Workflow)
        self.workflow = workflow
        if self._step_list is None:
            self._step_list = WorkflowStepList(editor, workflow)
            self.step_list_holder.append(self._step_list)
            self._step_list_workflow = workflow
            return
        if workflow is not self._step_list_workflow:
            self._step_list.set_workflow(workflow)
            self._step_list_workflow = workflow

    def add_step(self, anchor: Gtk.Widget):
        """Opens the step-type picker for the selected workflow."""
        if self._step_list is not None:
            self._step_list.add_step(anchor)
