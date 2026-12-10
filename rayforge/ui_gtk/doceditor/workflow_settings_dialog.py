"""Dialog for configuring workflow-level settings."""

from gettext import gettext as _
from typing import TYPE_CHECKING, Optional

from blinker import Signal
from gi.repository import Adw, Gtk

from ...core.workflow import Workflow
from ...core.workflow_registry import workflow_registry
from ..icons import get_icon
from ..shared.color_row import ColorRow
from ..shared.patched_dialog_window import PatchedDialogWindow
from ..shared.tab_switcher import DialogTabSwitcher
from .workflow_post_processors import WorkflowPostProcessorGroup
from .workflow_step_list import WorkflowStepList

if TYPE_CHECKING:
    from ...core.workflow import Workflow as WorkflowType
    from ...doceditor.editor import DocEditor


def _workflow_type_label(workflow_cls: type["WorkflowType"]) -> str:
    """The short name a workflow class is listed under."""
    return workflow_cls.TYPELABEL or workflow_cls.__name__


class WorkflowSettingsDialog(PatchedDialogWindow):
    """Configures a workflow's settings, steps, and post processors."""

    def __init__(
        self,
        workflow: Workflow,
        transient_for: Gtk.Window | None,
        editor: Optional["DocEditor"] = None,
        **kwargs,
    ):
        super().__init__(transient_for=transient_for, **kwargs)
        self.workflow = workflow
        self.editor = editor
        self.deleted = Signal()
        self._is_initializing = True

        self.set_title(_("{name} - Settings").format(name=workflow.name))
        self.set_default_size(600, 750)
        self.set_modal(False)

        main_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.set_content(main_box)
        header = self._build_header(main_box)

        self.stack = Gtk.Stack()
        self.stack.set_vexpand(True)
        main_box.append(self.stack)
        self._build_workflow_page()
        self._build_post_processing_page()

        self.tab_switcher = DialogTabSwitcher(self.stack)
        header.set_title_widget(self.tab_switcher)
        self.btn_workflow = self.tab_switcher.add_tab(
            "workflow", _("Workflow"), "layers-symbolic"
        )
        self.btn_post_processing = self.tab_switcher.add_tab(
            "post-processing",
            _("Post Processing"),
            "post-processor-symbolic",
        )
        self.tab_switcher.set_active("workflow")

        self._is_initializing = False
        self._connect_workflow_signals()
        self._sync_steps_state()
        self.connect("destroy", self._on_destroy)

    def _build_header(self, main_box: Gtk.Box) -> Adw.HeaderBar:
        header = Adw.HeaderBar()
        main_box.append(header)

        self.delete_button = Gtk.Button(label=_("Delete"))
        self.delete_button.add_css_class("destructive-action")
        self.delete_button.set_sensitive(self.editor is not None)
        self.delete_button.connect("clicked", self._on_delete_clicked)

        header.pack_end(self.delete_button)
        return header

    def _build_workflow_page(self):
        page = Adw.PreferencesPage()

        general_group = Adw.PreferencesGroup(
            title=_("General"),
            description=_(
                "Basic workflow settings such as its name and color."
            ),
        )
        page.add(general_group)

        self.name_row = Adw.EntryRow(title=_("Name"))
        self.name_row.set_text(self.workflow.name)
        self.name_row.connect("changed", self._on_name_changed)
        general_group.add(self.name_row)

        self._setup_model = Gtk.StringList()
        self.setup_row = Adw.ComboRow(
            title=_("Setup"),
            subtitle=_("Machine configuration used by this workflow"),
            model=self._setup_model,
        )
        self._setup_uids: list[str] = []
        doc = self.workflow.doc
        if doc is not None:
            for setup in doc.setups:
                self._setup_model.append(setup.name)
                self._setup_uids.append(setup.uid)
            if self.workflow.setup_uid in self._setup_uids:
                self.setup_row.set_selected(
                    self._setup_uids.index(self.workflow.setup_uid)
                )
        self.setup_row.connect("notify::selected", self._on_setup_changed)
        general_group.add(self.setup_row)

        self._workflow_types: list[type[Workflow]] = list(
            workflow_registry.all()
        )
        labels = [
            _workflow_type_label(workflow_cls)
            for workflow_cls in self._workflow_types
        ]
        self.workflow_type_row = Adw.ComboRow(
            title=_("Run order"),
            model=Gtk.StringList.new(labels),
        )
        current_name = type(self.workflow).__name__
        self.workflow_type_row.set_selected(Gtk.INVALID_LIST_POSITION)
        for index, workflow_cls in enumerate(self._workflow_types):
            if workflow_cls.__name__ == current_name:
                self.workflow_type_row.set_selected(index)
                break
        self._update_workflow_type_subtitle()
        self.workflow_type_row.set_sensitive(self.editor is not None)
        self.workflow_type_row.connect(
            "notify::selected", self._on_workflow_type_changed
        )
        general_group.add(self.workflow_type_row)

        self.color_row = ColorRow(
            title=_("Workflow Color"),
            subtitle=_(
                "Color used for this workflow's operations; steps override it"
            ),
            current=self.workflow.color,
            on_changed=self._on_color_changed,
        )
        general_group.add(self.color_row)

        self.enabled_row = Adw.SwitchRow(
            title=_("Enabled"),
            subtitle=_("Include this workflow when running the job"),
        )
        self.enabled_row.set_active(self.workflow.enabled)
        self.enabled_row.connect("notify::active", self._on_enabled_changed)
        general_group.add(self.enabled_row)

        self.steps_group = Adw.PreferencesGroup(
            title=_("Steps"),
            description=_("Steps run from top to bottom."),
        )
        page.add(self.steps_group)

        self.add_step_button = Gtk.Button(child=get_icon("add-symbolic"))
        self.add_step_button.add_css_class("flat")
        self.add_step_button.set_valign(Gtk.Align.CENTER)
        self.add_step_button.set_tooltip_text(_("Add New Step…"))
        self.add_step_button.set_sensitive(self.editor is not None)
        self.add_step_button.connect("clicked", self._on_add_step_clicked)
        self.steps_group.set_header_suffix(self.add_step_button)

        self.step_row: Adw.PreferencesRow | None = None
        self.step_list: WorkflowStepList | None = None
        if self.editor is not None:
            self.step_list = WorkflowStepList(self.editor, self.workflow)
            self.step_row = Adw.PreferencesRow()
            self.step_row.set_child(self.step_list)
            self.steps_group.add(self.step_row)

        self.empty_steps_box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL, spacing=6
        )
        self.empty_steps_box.set_margin_top(12)
        self.empty_steps_box.set_margin_bottom(12)
        self.empty_steps_box.set_margin_start(12)
        self.empty_steps_box.set_margin_end(12)
        empty_label = Gtk.Label(
            label=_("No steps yet — add a step to run this workflow"),
            xalign=0,
            wrap=True,
        )
        empty_label.add_css_class("dim-label")
        self.empty_steps_box.append(empty_label)
        empty_add_button = Gtk.Button(label=_("Add New Step…"))
        empty_add_button.add_css_class("suggested-action")
        empty_add_button.set_halign(Gtk.Align.START)
        empty_add_button.set_sensitive(self.editor is not None)
        empty_add_button.connect("clicked", self._on_add_step_clicked)
        self.empty_steps_box.append(empty_add_button)

        self.empty_steps_row = Adw.PreferencesRow()
        self.empty_steps_row.set_child(self.empty_steps_box)
        self.steps_group.add(self.empty_steps_row)

        scroll = Gtk.ScrolledWindow(
            child=page,
            hscrollbar_policy=Gtk.PolicyType.NEVER,
            vscrollbar_policy=Gtk.PolicyType.AUTOMATIC,
        )
        self.stack.add_named(scroll, "workflow")

    def _build_post_processing_page(self):
        page = Adw.PreferencesPage()
        self.post_processor_group = WorkflowPostProcessorGroup(
            self.workflow, self.editor
        )
        page.add(self.post_processor_group)
        scroll = Gtk.ScrolledWindow(
            child=page,
            hscrollbar_policy=Gtk.PolicyType.NEVER,
            vscrollbar_policy=Gtk.PolicyType.AUTOMATIC,
        )
        self.stack.add_named(scroll, "post-processing")

    def _connect_workflow_signals(self):
        self.workflow.updated.connect(self._on_workflow_changed)
        self.workflow.descendant_added.connect(self._on_workflow_changed)
        self.workflow.descendant_removed.connect(self._on_workflow_changed)

    def _disconnect_workflow_signals(self):
        self.workflow.updated.disconnect(self._on_workflow_changed)
        self.workflow.descendant_added.disconnect(self._on_workflow_changed)
        self.workflow.descendant_removed.disconnect(self._on_workflow_changed)

    def _on_workflow_changed(self, sender, **kwargs):
        self._sync_steps_state()

    def _sync_steps_state(self):
        has_steps = bool(self.workflow.steps)
        self.empty_steps_box.set_visible(not has_steps)
        self.empty_steps_row.set_visible(not has_steps)
        if self.step_row is not None:
            self.step_row.set_visible(has_steps)

    def _on_destroy(self, *_args):
        self._disconnect_workflow_signals()

    def _on_add_step_clicked(self, button: Gtk.Button):
        if self.step_list is not None:
            self.step_list.add_step(button)

    def _on_delete_clicked(self, _button):
        if self.editor is not None:
            self.editor.workflow.delete_workflow(self.workflow)
            self.deleted.send(self)
        self.close()

    def _on_name_changed(self, row: Adw.EntryRow):
        if self._is_initializing:
            return
        new_name = row.get_text().strip()
        if not new_name or new_name == self.workflow.name:
            return
        if self.editor is not None:
            self.editor.workflow.rename_workflow(self.workflow, new_name)
        else:
            self.workflow.name = new_name
        self.set_title(_("{name} - Settings").format(name=new_name))

    def _on_setup_changed(self, row: Adw.ComboRow, _param):
        if self._is_initializing:
            return
        index = row.get_selected()
        if not 0 <= index < len(self._setup_uids):
            return
        uid = self._setup_uids[index]
        if uid == self.workflow.setup_uid:
            return
        doc = self.workflow.doc
        if self.editor is not None and doc is not None:
            setup = next(
                (item for item in doc.setups if item.uid == uid), None
            )
            if setup is not None:
                self.editor.workflow.set_workflow_setup(self.workflow, setup)

    def _on_color_changed(self, color: str | None):
        if self._is_initializing:
            return
        if color == self.workflow.color:
            return
        if self.editor is not None:
            self.editor.workflow.set_workflow_color(self.workflow, color)
        else:
            self.workflow.set_color(color)

    def _on_enabled_changed(self, row: Adw.SwitchRow, _param):
        if self._is_initializing:
            return
        enabled = row.get_active()
        if enabled == self.workflow.enabled:
            return
        if self.editor is not None:
            self.editor.workflow.set_workflow_enabled(self.workflow, enabled)
        else:
            self.workflow.set_enabled(enabled)

    def _update_workflow_type_subtitle(self):
        """Shows what the selected workflow class does, under its name."""
        index = self.workflow_type_row.get_selected()
        if not 0 <= index < len(self._workflow_types):
            self.workflow_type_row.set_subtitle(
                self.workflow.DESCRIPTION
                or _("In what order this workflow runs its work")
            )
            return
        description = self._workflow_types[index].DESCRIPTION
        self.workflow_type_row.set_subtitle(
            description or _("In what order this workflow runs its work")
        )

    def _on_workflow_type_changed(self, row: Adw.ComboRow, _param):
        """Swaps the workflow for a converted one of another class.

        A conversion changes how the same work runs, so the warnings say
        what changes before it happens. The dialog follows the new
        workflow, because the old object is no longer in the document.
        """
        if self._is_initializing or self.editor is None:
            return
        index = row.get_selected()
        if not 0 <= index < len(self._workflow_types):
            return
        self._update_workflow_type_subtitle()
        workflow_cls = self._workflow_types[index]
        if type(self.workflow) is workflow_cls:
            return
        warnings = workflow_cls.conversion_warnings()
        if not warnings:
            self._apply_workflow_type(workflow_cls)
            return
        self._confirm_conversion(workflow_cls, warnings)

    def _apply_workflow_type(self, workflow_cls: type[Workflow]):
        """Converts the workflow and follows the object that replaces it.

        The old workflow leaves the document, so its parent is read
        before the conversion. Every part of the dialog that holds a
        workflow reference is rebound to the replacement; otherwise the
        open dialog would keep editing a detached object.
        """
        editor = self.editor
        if editor is None:
            return
        old = self.workflow
        parent = old.parent
        if parent is None:
            return
        editor.workflow.set_workflow_type(old, workflow_cls)
        replacement = next(
            (
                child
                for child in parent.children
                if child.uid == old.uid and child is not old
            ),
            None,
        )
        if not isinstance(replacement, Workflow):
            return
        self._disconnect_workflow_signals()
        self.workflow = replacement
        self._connect_workflow_signals()
        if self.step_list is not None:
            self.step_list.set_workflow(replacement)
        self.post_processor_group.set_workflow(replacement)
        self._sync_steps_state()

    @staticmethod
    def _build_warnings(warnings: list[str]) -> Gtk.Widget:
        """The conversion's warnings, one wrapped row each."""
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        for warning in warnings:
            label = Gtk.Label(label=warning, wrap=True, xalign=0)
            box.append(label)
        return box

    def _confirm_conversion(
        self, workflow_cls: type[Workflow], warnings: list[str]
    ):
        """Asks before a conversion that changes the overall run order."""
        dialog = Adw.AlertDialog(heading=_("Change the run order?"))
        dialog.set_extra_child(self._build_warnings(warnings))
        dialog.add_response("cancel", _("Cancel"))
        dialog.add_response("change", _("Change"))
        dialog.set_response_appearance(
            "change", Adw.ResponseAppearance.SUGGESTED
        )
        dialog.set_default_response("cancel")
        dialog.set_close_response("cancel")

        def on_response(_dialog, response_id: str):
            if response_id == "change":
                self._apply_workflow_type(workflow_cls)
            else:
                self._select_current_workflow_type()

        dialog.connect("response", on_response)
        dialog.present(self)

    def _select_current_workflow_type(self):
        """Puts the combo back on the workflow's actual class."""
        self._is_initializing = True
        current_name = type(self.workflow).__name__
        self.workflow_type_row.set_selected(Gtk.INVALID_LIST_POSITION)
        for index, workflow_cls in enumerate(self._workflow_types):
            if workflow_cls.__name__ == current_name:
                self.workflow_type_row.set_selected(index)
                break
        self._update_workflow_type_subtitle()
        self._is_initializing = False
