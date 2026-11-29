import logging
from gettext import gettext as _
from gettext import ngettext
from typing import TYPE_CHECKING

from blinker import Signal
from gi.repository import Adw, GLib, Gtk

from ...context import get_context
from ...core.group import Group
from ...core.item import DocItem
from ...core.step import Step
from ...core.stock import StockItem
from ...core.workflow import Workflow
from ...core.workpiece import WorkPiece
from ..icons import get_icon
from ..shared.expander import Expander
from .property_providers import (
    PropertyProvider,
    WorkflowPropertyProvider,
    property_provider_registry,
)

if TYPE_CHECKING:
    from ...doceditor.editor import DocEditor


logger = logging.getLogger(__name__)


class DocItemPropertiesWidget(Gtk.Box):
    """
    An orchestrator widget that displays properties for selected document
    items.

    It composes its UI from a set of registered "Property Provider" components,
    each responsible for a specific aspect of an item (e.g., transformation,
    source file, tabs). It manages persistent widgets to avoid interrupting
    user edits.

    Providers with ``separate_group = True`` each get their own Expander
    card, visually separated from the main item properties card.
    """

    def __init__(
        self,
        editor: "DocEditor",
        items: list[DocItem] | None = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, orientation=Gtk.Orientation.VERTICAL, **kwargs)

        self.editor = editor
        self.items: list[DocItem] = []
        self.workflow_settings_requested = Signal()

        self._main_expander = Expander()
        self._main_expander.set_expanded(True)
        self._main_expander.set_title(_("Item Properties"))
        self.append(self._main_expander)

        self._workflow_add_button = Gtk.Button(child=get_icon("add-symbolic"))
        self._workflow_add_button.add_css_class("flat")
        self._workflow_add_button.set_tooltip_text(_("Add New Step…"))
        self._workflow_add_button.set_visible(False)
        self._workflow_add_button.connect(
            "clicked", self._on_workflow_add_step
        )
        self._main_expander.add_suffix(self._workflow_add_button)

        self._workflow_settings_button = Gtk.Button(
            child=get_icon("settings-symbolic")
        )
        self._workflow_settings_button.add_css_class("flat")
        self._workflow_settings_button.set_tooltip_text(
            _("Workflow Settings…")
        )
        self._workflow_settings_button.set_visible(False)
        self._workflow_settings_button.connect(
            "clicked", self._on_workflow_settings_clicked
        )
        self._main_expander.add_suffix(self._workflow_settings_button)

        self._rows_container = Gtk.ListBox()
        self._rows_container.set_selection_mode(Gtk.SelectionMode.NONE)
        self._main_expander.set_child(self._rows_container)

        self._name_row = Adw.EntryRow(title=_("Name"))
        self._name_row.set_show_apply_button(False)
        self._name_row.connect("apply", self._on_name_applied)
        self._name_row.set_visible(False)
        self._rows_container.append(self._name_row)

        self.providers: list[PropertyProvider] = (
            property_provider_registry.create_instances()
        )
        self._provider_widget_map: list[
            tuple[PropertyProvider, list[Gtk.Widget]]
        ] = []
        self._separate_groups: list[
            tuple[PropertyProvider, list[Gtk.Widget], Expander]
        ] = []
        self._initialize_providers_ui()

        self._machine = None
        self._ui_update_source_id: int | None = None
        self._connect_signals()

        self.set_items(items)

    def _connect_signals(self):
        """Connect to config and machine signals."""
        config = get_context().config
        config.changed.connect(self._on_config_changed)
        self._connect_machine_signals()

    def _connect_machine_signals(self):
        """Connect to machine signals to update UI when WCS changes."""
        machine = get_context().machine
        if machine and machine != self._machine:
            if self._machine:
                self._machine.changed.disconnect(self._on_machine_changed)
            self._machine = machine
            machine.changed.connect(self._on_machine_changed)

    def begin_rename(self):
        """Focuses the inline name entry for the selected item."""
        if self._name_row.get_visible():
            self._name_row.grab_focus()

    def _sync_name_row(self):
        """Shows the inline name entry while exactly one item is selected."""
        single = self.items[0] if len(self.items) == 1 else None
        # Workflows have their own name row in their property provider.
        if single is None or isinstance(single, Workflow):
            self._name_row.set_visible(False)
            return
        self._name_row.set_visible(True)
        if self._name_row.get_text() != single.name:
            self._name_row.set_text(single.name)

    def _on_name_applied(self, row):
        """Commits an inline rename of the selected item."""
        if len(self.items) != 1:
            return
        item = self.items[0]
        new_name = row.get_text().strip()
        if new_name and new_name != item.name:
            self.editor.edit.rename_item(item, new_name)

    def _on_config_changed(self, config):
        """Handle config changes (including machine switching)."""
        self._connect_machine_signals()
        if self.items:
            self._update_ui()

    def _on_machine_changed(self, machine):
        """Handle machine changes (including WCS selection/offset changes)."""
        if self.items:
            self._update_ui()

    def _initialize_providers_ui(self):
        """
        Creates all widgets for all providers one time and adds them to the
        appropriate container in a hidden state.
        """
        for provider in self.providers:
            widgets = provider.create_widgets()
            if provider.separate_group:
                expander = Expander()
                expander.set_expanded(True)
                if provider.group_title:
                    expander.set_title(provider.group_title)
                container = Gtk.ListBox()
                container.set_selection_mode(Gtk.SelectionMode.NONE)
                expander.set_child(container)
                for widget in widgets:
                    widget.set_visible(False)
                    container.append(widget)
                self._separate_groups.append((provider, widgets, expander))
                expander.set_margin_top(6)
                self.append(expander)
            else:
                self._provider_widget_map.append((provider, widgets))
                for widget in widgets:
                    widget.set_visible(False)
                    self._rows_container.append(widget)

    def set_items(self, items: list[DocItem] | None):
        """Sets the currently selected items and updates the UI."""
        self._cancel_pending_ui_update()
        for item in self.items:
            item.updated.disconnect(self._on_item_data_changed)
            item.transform_changed.disconnect(self._on_item_data_changed)
            item.renamed.disconnect(self._on_item_data_changed)
            item.descendant_added.disconnect(self._on_item_data_changed)
            item.descendant_removed.disconnect(self._on_item_data_changed)

        self.items = items or []

        count = len(self.items)
        if count == 1:
            self._main_expander.set_subtitle(_("1 item selected"))
        elif count > 1:
            self._main_expander.set_subtitle(
                _("{count} items selected").format(count=count)
            )
        else:
            self._main_expander.set_subtitle("")

        for item in self.items:
            item.updated.connect(self._on_item_data_changed)
            item.transform_changed.connect(self._on_item_data_changed)
            item.renamed.connect(self._on_item_data_changed)
            item.descendant_added.connect(self._on_item_data_changed)
            item.descendant_removed.connect(self._on_item_data_changed)

        self._update_ui()

    def _on_item_data_changed(self, item, **kwargs):
        """
        Handles data changes from the DocItem model by scheduling a UI
        update on idle.

        The update must not run synchronously: while a command moves
        several items one by one, every intermediate matrix fires this
        signal, and a synchronous refresh would read and display the
        group properties of a half-applied change. Deferring to idle
        coalesces those notifications into one refresh that observes
        the settled state.
        """
        logger.debug(
            f"Item data changed for {item.name}, scheduling UI update."
        )
        if self._ui_update_source_id is not None:
            return
        self._ui_update_source_id = GLib.idle_add(self._on_idle_ui_update)

    def _on_idle_ui_update(self) -> bool:
        self._ui_update_source_id = None
        if self.items:
            self._update_ui()
        return GLib.SOURCE_REMOVE

    def _cancel_pending_ui_update(self):
        if self._ui_update_source_id is not None:
            GLib.source_remove(self._ui_update_source_id)
            self._ui_update_source_id = None

    def _update_ui(self):
        """
        Updates the UI by querying all registered property providers and
        managing the visibility and content of their persistent widgets.
        """
        self._sync_name_row()
        if not self.items:
            self._main_expander.set_sensitive(False)
            self._main_expander.set_title(_("Item Properties"))
            for provider, widgets in self._provider_widget_map:
                for widget in widgets:
                    widget.set_visible(False)
            for provider, widgets, expander in self._separate_groups:
                for widget in widgets:
                    widget.set_visible(False)
                expander.set_visible(False)
            self._workflow_add_button.set_visible(False)
            self._workflow_settings_button.set_visible(False)
            return

        self._main_expander.set_sensitive(True)
        self._update_title(self.items[0])
        is_workflow = len(self.items) == 1 and isinstance(
            self.items[0], Workflow
        )
        self._workflow_add_button.set_visible(is_workflow)
        self._workflow_settings_button.set_visible(is_workflow)

        for provider, widgets in self._provider_widget_map:
            can_handle = provider.can_handle(self.items)
            for widget in widgets:
                widget.set_visible(can_handle)

            if can_handle:
                provider.update_widgets(self.editor, self.items)

        for provider, widgets, expander in self._separate_groups:
            can_handle = provider.can_handle(self.items)
            for widget in widgets:
                widget.set_visible(can_handle)
            expander.set_visible(can_handle)

            if can_handle:
                provider.update_widgets(self.editor, self.items)
                expander.set_subtitle(provider.group_subtitle)

    def _on_workflow_settings_clicked(self, _button: Gtk.Button):
        if len(self.items) == 1 and isinstance(self.items[0], Workflow):
            self.workflow_settings_requested.send(self, workflow=self.items[0])

    def _on_workflow_add_step(self, button: Gtk.Button):
        for provider in self.providers:
            if isinstance(provider, WorkflowPropertyProvider):
                provider.add_step(button)
                return

    def _update_title(self, item: DocItem):
        """Sets the main title of the expander based on selection."""
        if len(self.items) > 1:
            self._main_expander.set_title(_("Multiple Items"))
        elif isinstance(item, StockItem):
            self._main_expander.set_title(_("Stock Properties"))
        elif isinstance(item, WorkPiece):
            self._main_expander.set_title(_("Workpiece Properties"))
        elif isinstance(item, Group):
            self._main_expander.set_title(_("Group Properties"))
        elif isinstance(item, Step):
            self._main_expander.set_title(_("Step Properties"))
        elif isinstance(item, Workflow):
            self._main_expander.set_title(item.name)
            count = len(item.steps)
            self._main_expander.set_subtitle(
                ngettext("{n} step", "{n} steps", count).format(n=count)
            )
        else:
            self._main_expander.set_title(_("Item Properties"))
