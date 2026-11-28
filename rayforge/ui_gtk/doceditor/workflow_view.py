import logging
from gettext import gettext as _
from typing import TYPE_CHECKING

from gi.repository import Gtk

from ...core.workflow import Workflow
from ..icons import get_icon
from ..shared.expander import ExpanderWithButton
from .workflow_settings_dialog import WorkflowSettingsDialog
from .workflow_step_list import WorkflowStepList

if TYPE_CHECKING:
    from ...doceditor.editor import DocEditor

logger = logging.getLogger(__name__)


class WorkflowView(ExpanderWithButton):
    """
    A widget that displays a collapsible, reorderable list of Steps
    for a given Workflow.
    """

    def __init__(
        self,
        editor: "DocEditor",
        workflow: Workflow,
        **kwargs,
    ):
        super().__init__(button_label=_("Add New Step..."), **kwargs)
        self.workflow: Workflow | None = None
        self.editor = editor
        self.set_expanded(True)

        self.step_list = WorkflowStepList(editor, workflow)
        self.append_content(self.step_list)

        self.add_button.connect("clicked", self.on_button_add_clicked)

        self.settings_button = Gtk.Button(child=get_icon("settings-symbolic"))
        self.settings_button.add_css_class("flat")
        self.settings_button.set_tooltip_text(_("Workflow Settings"))
        self.settings_button.connect("clicked", self._on_settings_clicked)
        self.add_suffix(self.settings_button)
        self._settings_dialog: WorkflowSettingsDialog | None = None

        self.set_workflow(workflow)

    def _on_settings_clicked(self, button):
        if self.workflow is None:
            return
        if self._settings_dialog is not None:
            self._settings_dialog.present()
            return
        root = self.get_root()
        self._settings_dialog = WorkflowSettingsDialog(
            workflow=self.workflow,
            transient_for=root if isinstance(root, Gtk.Window) else None,
            editor=self.editor,
        )
        self._settings_dialog.connect(
            "destroy", self._on_settings_dialog_destroy
        )
        self._settings_dialog.present()

    def _on_settings_dialog_destroy(self, *_args):
        self._settings_dialog = None

    def set_workflow(self, workflow: Workflow | None):
        """Sets the view to display a different workflow."""
        if self._settings_dialog is not None:
            self._settings_dialog.close()
            self._settings_dialog = None
        if self.workflow:
            try:
                # Disconnect old handlers
                self.workflow.updated.disconnect(self.on_workflow_changed)
                self.workflow.renamed.disconnect(self.on_workflow_renamed)
                self.workflow.descendant_added.disconnect(
                    self.on_workflow_changed
                )
                self.workflow.descendant_removed.disconnect(
                    self.on_workflow_changed
                )
                self.workflow.descendant_updated.disconnect(
                    self.on_workflow_changed
                )
            except (TypeError, ValueError):
                pass

        self.workflow = workflow
        self.set_visible(bool(self.workflow))
        self.step_list.set_workflow(workflow)

        if self.workflow:
            # Connect to signals that indicate a change in the workflow's
            # properties or its list of children.
            self.workflow.updated.connect(self.on_workflow_changed)
            self.workflow.renamed.connect(self.on_workflow_renamed)
            self.workflow.descendant_added.connect(self.on_workflow_changed)
            self.workflow.descendant_removed.connect(self.on_workflow_changed)
            self.workflow.descendant_updated.connect(self.on_workflow_changed)
            # Trigger initial full population and metadata update
            self.on_workflow_changed(self.workflow)

    def on_workflow_renamed(self, sender):
        """A workflow rename only changes the displayed title."""
        if self.workflow:
            self.set_title(self.workflow.name)

    def on_workflow_changed(self, sender, **kwargs):
        """
        Handles any change to the workflow (structural or property) by
        updating the metadata.
        """
        if not self.workflow:
            return

        count = len(self.workflow.steps)
        self.set_title(self.workflow.name)
        self.set_subtitle(
            _("{count} step").format(count=count)
            if count == 1
            else _("{count} steps").format(count=count)
        )

    def on_button_add_clicked(self, button):
        """Shows a popup to select and add a new step type."""
        self.step_list.add_step(button)
