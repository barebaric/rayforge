"""The Parts/Operations sidebar shown next to the canvas."""

from __future__ import annotations

from collections.abc import Callable
from gettext import gettext as _
from gettext import ngettext
from typing import TYPE_CHECKING

from blinker import Signal
from gi.repository import Gio, GLib, GObject, Gtk, Pango

from ...core.doc import Doc
from ...core.item import DocItem
from ...core.layer import Layer
from ...core.step import Step
from ...core.stock import StockItem
from ...core.workflow import Workflow
from ...core.workpiece import WorkPiece
from ...ui_gtk.doceditor.layer_settings_dialog import (
    LayerSettingsDialog,
)
from ...ui_gtk.doceditor.step_settings.dialog import StepSettingsDialog
from ...ui_gtk.doceditor.workflow_settings_dialog import (
    WorkflowSettingsDialog,
)
from ...ui_gtk.icons import get_icon
from .node import show_row_menu
from .operations_tree import OperationsTree
from .parts_tree import PartsTree

if TYPE_CHECKING:
    from ...doceditor.editor import DocEditor


class LayerListItem(GObject.Object):
    """One layer in the sidebar's layer dropdown."""

    __gtype_name__ = "LayerListItem"

    def __init__(self, layer: Layer, label: str, subtitle: str):
        super().__init__()
        self.layer = layer
        self.label = label
        self.subtitle = subtitle


class LayerDropdown(Gtk.DropDown):
    """A layer selector with an icon, name, and part count."""

    __gtype_name__ = "LayerDropdown"

    def __init__(self):
        self._model = Gio.ListStore.new(LayerListItem)
        expression = Gtk.ClosureExpression.new(
            str,
            lambda item: item.label if item else "",
            None,
        )
        super().__init__(model=self._model, expression=expression)

        factory = Gtk.SignalListItemFactory()
        factory.connect("setup", self._on_setup)
        factory.connect("bind", self._on_bind)
        self.set_factory(factory)

    def _on_setup(self, _factory, list_item):
        box = Gtk.Box(spacing=8)
        icon_box = Gtk.Box(valign=Gtk.Align.CENTER)
        box.append(icon_box)

        text_box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL, valign=Gtk.Align.CENTER
        )
        name_label = Gtk.Label(xalign=0, ellipsize=Pango.EllipsizeMode.END)
        subtitle_label = Gtk.Label(xalign=0, ellipsize=Pango.EllipsizeMode.END)
        subtitle_label.add_css_class("caption")
        subtitle_label.add_css_class("dim-label")
        text_box.append(name_label)
        text_box.append(subtitle_label)
        box.append(text_box)

        list_item.set_child(box)
        list_item.icon_box = icon_box
        list_item.name_label = name_label
        list_item.subtitle_label = subtitle_label

    def _on_bind(self, _factory, list_item):
        item = list_item.get_item()
        if item is None:
            return
        icon = get_icon("layer-symbolic")
        old = list_item.icon_box.get_first_child()
        if old is not None:
            list_item.icon_box.remove(old)
        list_item.icon_box.append(icon)
        list_item.name_label.set_text(item.label)
        list_item.subtitle_label.set_text(item.subtitle)

    def set_layers(
        self,
        layers: list[Layer],
        labels: list[str],
        subtitles: list[str],
    ):
        """Replaces the model contents."""
        self._model.remove_all()
        for layer, label, subtitle in zip(layers, labels, subtitles):
            self._model.append(LayerListItem(layer, label, subtitle))

    def layer_at(self, index: int) -> Layer | None:
        item = self._model.get_item(index)
        return item.layer if item is not None else None

    def label_at(self, index: int) -> str:
        item = self._model.get_item(index)
        return item.label if item is not None else ""

    def subtitle_at(self, index: int) -> str:
        item = self._model.get_item(index)
        return item.subtitle if item is not None else ""


class Sidebar(Gtk.Box):
    """The document sidebar with stacked Parts and Operations panes.

    The layer selector at the top drives the active layer. The Parts
    pane shows that layer's stock, groups and parts above the
    Operations pane, which shows every workflow in run order. The
    Parts pane can be folded and resized; both panes stay visible so
    parts can be dragged onto workflows and steps. Model edits go
    through the editor's undoable commands; the current selection is
    reported via :attr:`item_selected`.
    """

    def __init__(self, editor: DocEditor):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.editor = editor
        self.item_selected = Signal()

        config = self.editor.context.config
        self._doc: Doc | None = None
        self._layer_signature: tuple[tuple[str, str, str], ...] | None = None
        self._machine = None
        self._machine_changed_handler = None
        self._config_changed_handler = None
        self._syncing_layers = False
        self._layer_settings_dialog: LayerSettingsDialog | None = None
        self._workflow_settings_dialog: WorkflowSettingsDialog | None = None
        self._workflow_settings_workflow: Workflow | None = None
        self._layer_dropdown: Gtk.DropDown | None = None
        self._parts_visible = config.sidebar_parts_visible
        self._syncing_parts_visibility = False
        self._syncing_split = False
        self._parts_position_timeout_id: int | None = None
        self._selected_ops_part: tuple[Workflow, Step | None, WorkPiece] | None
        self._selected_ops_part = None

        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        header.set_margin_start(8)
        header.set_margin_end(8)
        header.set_margin_top(8)
        header.set_margin_bottom(8)
        self._layer_buttons = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL, spacing=4
        )
        self._layer_buttons.set_hexpand(True)
        header.append(self._layer_buttons)
        self._add_layer_button = Gtk.Button(child=get_icon("add-symbolic"))
        self._add_layer_button.add_css_class("flat")
        self._add_layer_button.set_size_request(28, 28)
        self._add_layer_button.set_valign(Gtk.Align.CENTER)
        self._add_layer_button.set_tooltip_text(_("Add Layer"))
        self._add_layer_button.connect("clicked", self._on_add_layer_clicked)
        header.append(self._add_layer_button)
        self._layer_settings_button = Gtk.Button(
            child=get_icon("settings-symbolic")
        )
        self._layer_settings_button.add_css_class("flat")
        self._layer_settings_button.set_tooltip_text(_("Layer Settings"))
        self._layer_settings_button.connect(
            "clicked", self._on_layer_settings_clicked
        )
        header.append(self._layer_settings_button)
        self.append(header)

        self.parts_tree = PartsTree()
        self.operations_tree = OperationsTree()
        self.parts_tree.set_vexpand(True)
        self.operations_tree.set_vexpand(True)
        self.parts_tree.set_size_request(-1, 80)
        self.operations_tree.set_size_request(-1, 120)

        self._parts_toggle = Gtk.ToggleButton()
        self._parts_toggle.add_css_class("flat")
        self._parts_toggle.set_hexpand(True)
        self._parts_toggle.set_margin_start(4)
        self._parts_toggle.set_margin_end(4)
        self._parts_toggle.set_margin_top(2)
        self._parts_toggle.set_margin_bottom(2)
        self._parts_toggle.set_tooltip_text(_("Show or hide the parts list"))
        self._parts_toggle.set_child(self._build_parts_header())
        self._parts_toggle.connect("toggled", self._on_parts_toggled)

        self._parts_pane = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self._parts_pane.append(self._parts_toggle)
        self._parts_pane.append(self.parts_tree)

        self._split = Gtk.Paned(orientation=Gtk.Orientation.VERTICAL)
        self._split.set_start_child(self._parts_pane)
        self._split.set_end_child(self.operations_tree)
        self._split.set_resize_start_child(False)
        self._split.set_resize_end_child(True)
        self._split.set_shrink_start_child(False)
        self._split.set_shrink_end_child(False)
        self._split.set_wide_handle(True)
        self._split.connect(
            "notify::position", self._on_parts_position_changed
        )
        self.append(self._split)

        self.parts_tree.selection_changed.connect(self._on_selection_changed)
        self.operations_tree.selection_changed.connect(
            self._on_selection_changed
        )
        self.parts_tree.rename_requested.connect(self._on_rename_requested)
        self.operations_tree.rename_requested.connect(
            self._on_rename_requested
        )
        self.parts_tree.visibility_toggled.connect(self._on_visibility_toggled)
        self.operations_tree.workflow_requested.connect(
            self._on_workflow_requested
        )
        self.operations_tree.visibility_toggled.connect(
            self._on_workflow_visibility_toggled
        )
        self.operations_tree.workflow_enabled_toggled.connect(
            self._on_workflow_enabled_toggled
        )
        self.operations_tree.workflow_settings_requested.connect(
            self._on_workflow_settings_requested
        )
        self.operations_tree.workflow_delete_requested.connect(
            self._on_workflow_delete_requested
        )
        self.operations_tree.step_settings_requested.connect(
            self._on_step_settings_requested
        )
        self.operations_tree.step_delete_requested.connect(
            self._on_step_delete_requested
        )
        self.operations_tree.workflow_parts_changed.connect(
            self._on_workflow_parts_changed
        )
        self.operations_tree.step_parts_changed.connect(
            self._on_step_parts_changed
        )
        self.operations_tree.workflow_reorder_requested.connect(
            self._on_workflow_reorder_requested
        )
        self.operations_tree.workpiece_assignment_requested.connect(
            self._on_workpiece_assignment_requested
        )
        self.parts_tree.drag_ended.connect(
            self._on_parts_drag_ended, weak=False
        )

        self.set_size_request(220, -1)
        self._connect_machine()
        self._config_changed_handler = config.changed.connect(
            self._on_config_changed
        )
        self._apply_parts_visibility(
            config.sidebar_parts_visible, persist=False
        )
        GLib.idle_add(self._restore_parts_split)

    def _build_parts_header(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        box.set_hexpand(True)
        self._parts_chevron_box = Gtk.Box()
        self._parts_chevron_box.set_valign(Gtk.Align.CENTER)
        box.append(self._parts_chevron_box)
        title = Gtk.Label(label=_("Parts"), xalign=0)
        title.add_css_class("heading")
        title.set_hexpand(True)
        box.append(title)
        self._parts_count_label = Gtk.Label(xalign=1)
        self._parts_count_label.add_css_class("caption")
        self._parts_count_label.add_css_class("dim-label")
        box.append(self._parts_count_label)
        self._update_parts_chevron(self._parts_visible)
        return box

    def _update_parts_chevron(self, expanded: bool):
        old = self._parts_chevron_box.get_first_child()
        if old is not None:
            self._parts_chevron_box.remove(old)
        icon = get_icon(
            "go-down-symbolic" if expanded else "chevron-right-symbolic"
        )
        icon.set_pixel_size(12)
        self._parts_chevron_box.append(icon)

    def _parts_header_height(self) -> int:
        _minimum, natural, _min_base, _nat_base = self._parts_toggle.measure(
            Gtk.Orientation.VERTICAL, -1
        )
        return int(natural) + 4

    def _on_parts_toggled(self, button: Gtk.ToggleButton):
        if self._syncing_parts_visibility:
            return
        self._apply_parts_visibility(button.get_active(), persist=True)

    def set_parts_pane_visible(self, visible: bool):
        """Expands or folds the Parts pane and persists the choice."""
        self._apply_parts_visibility(visible, persist=True)

    def _apply_parts_visibility(self, visible: bool, persist: bool):
        if self._syncing_parts_visibility:
            return
        self._syncing_parts_visibility = True
        try:
            self._parts_visible = visible
            self._parts_toggle.set_active(visible)
            self._update_parts_chevron(visible)
            if visible:
                self.parts_tree.set_visible(True)
                GLib.idle_add(self._restore_parts_split)
            else:
                self._save_parts_height_now()
                self.parts_tree.set_visible(False)
                GLib.idle_add(self._collapse_parts_split)
            if persist:
                config = self.editor.context.config
                config.set_sidebar_parts_visible(visible)
        finally:
            self._syncing_parts_visibility = False

    def _restore_parts_split(self) -> bool:
        if not self._parts_visible:
            return GLib.SOURCE_REMOVE
        config = self.editor.context.config
        header = self._parts_header_height()
        height = max(int(config.sidebar_parts_height), header + 48)
        available = self._split.get_height() - 120
        if available > header:
            height = min(height, available)
        self._syncing_split = True
        try:
            self._split.set_position(height)
        finally:
            self._syncing_split = False
        return GLib.SOURCE_REMOVE

    def _collapse_parts_split(self) -> bool:
        self._syncing_split = True
        try:
            self._split.set_position(self._parts_header_height())
        finally:
            self._syncing_split = False
        return GLib.SOURCE_REMOVE

    def _save_parts_height_now(self):
        if not self.parts_tree.get_visible():
            return
        position = self._split.get_position()
        header = self._parts_header_height()
        if position > header:
            self.editor.context.config.set_sidebar_parts_height(position)

    def _on_parts_position_changed(self, paned, _pspec):
        if self._syncing_split:
            return
        if not self._parts_visible:
            if paned.get_position() != self._parts_header_height():
                GLib.idle_add(self._collapse_parts_split)
            return
        if self._parts_position_timeout_id is not None:
            GLib.source_remove(self._parts_position_timeout_id)
        self._parts_position_timeout_id = GLib.timeout_add(
            400, self._save_parts_position
        )

    def _save_parts_position(self) -> bool:
        self._parts_position_timeout_id = None
        if self._parts_visible:
            position = self._split.get_position()
            if position > self._parts_header_height():
                self.editor.context.config.set_sidebar_parts_height(position)
        return GLib.SOURCE_REMOVE

    def _connect_machine(self):
        machine = self.editor.context.machine
        if machine is self._machine:
            return
        if self._machine is not None and self._machine_changed_handler:
            self._machine.changed.disconnect(self._machine_changed_handler)
        self._machine = machine
        self._machine_changed_handler = None
        if machine is not None:
            self._machine_changed_handler = machine.changed.connect(
                self._on_machine_changed
            )

    def _on_config_changed(self, config):
        self._connect_machine()
        self._sync_layers()
        current = self.editor.context.config
        if current.sidebar_parts_visible != self._parts_visible:
            self._apply_parts_visibility(
                current.sidebar_parts_visible, persist=False
            )

    def _on_machine_changed(self, machine):
        self._sync_layers()

    # ── Document ──────────────────────────────────────────────────

    def set_doc(self, doc: Doc | None):
        if self._doc is doc:
            return
        self._close_workflow_settings()
        if self._doc is not None:
            self._disconnect(self._doc)
        self._doc = doc
        self.parts_tree.set_doc(doc)
        self.operations_tree.set_doc(doc)
        if doc is not None:
            doc.descendant_added.connect(self._on_layers_changed)
            doc.descendant_removed.connect(self._on_layers_changed)
            doc.descendant_updated.connect(self._on_layers_changed)
            doc.descendant_renamed.connect(self._on_layers_changed)
            doc.active_layer_changed.connect(self._on_active_layer_changed)
        self._layer_signature = None
        self._sync_layers()

    def _disconnect(self, doc: Doc):
        doc.descendant_added.disconnect(self._on_layers_changed)
        doc.descendant_removed.disconnect(self._on_layers_changed)
        doc.descendant_updated.disconnect(self._on_layers_changed)
        doc.descendant_renamed.disconnect(self._on_layers_changed)
        doc.active_layer_changed.disconnect(self._on_active_layer_changed)

    def do_destroy(self):
        self._close_layer_settings()
        self._close_workflow_settings()
        if self._parts_position_timeout_id is not None:
            GLib.source_remove(self._parts_position_timeout_id)
            self._parts_position_timeout_id = None
        if self._machine is not None and self._machine_changed_handler:
            self._machine.changed.disconnect(self._machine_changed_handler)
            self._machine_changed_handler = None
        if self._config_changed_handler is not None:
            self.editor.context.config.changed.disconnect(
                self._config_changed_handler
            )
            self._config_changed_handler = None
        if self._doc is not None:
            self._disconnect(self._doc)
            self._doc = None

    def refresh(self):
        """Rebuilds both trees and the layer list from the document."""
        self.parts_tree.refresh()
        self.operations_tree.refresh()
        self._sync_layers()

    # ── Layer selector ────────────────────────────────────────────

    def _on_layers_changed(self, sender, **kwargs):
        self._sync_layers()

    def _on_active_layer_changed(self, sender):
        self._close_layer_settings()
        self._sync_layers()

    def _sync_layers(self):
        doc = self._doc
        layers = doc.layers if doc is not None else []
        signature = tuple(
            (
                layer.uid,
                self._layer_display_name(layer),
                self._layer_description(layer),
            )
            for layer in layers
        )
        if signature != self._layer_signature:
            self._layer_signature = signature
            self._rebuild_layer_selector(layers)
        active = doc.active_layer if doc is not None and doc.layers else None
        index = next(
            (i for i, layer in enumerate(layers) if layer is active), 0
        )
        self._syncing_layers = True
        if self._layer_dropdown is not None:
            self._layer_dropdown.set_selected(index)
        self._syncing_layers = False
        self.parts_tree.set_layer(
            doc.active_layer if doc is not None and doc.layers else None
        )
        count = len(active.all_workpieces) if active is not None else 0
        self._parts_count_label.set_text(
            ngettext("{n} part", "{n} parts", count).format(n=count)
        )
        self.operations_tree.refresh_quick_colors()

    @staticmethod
    def _layer_display_name(layer: Layer) -> str:
        """Returns the layer label, marking hidden layers."""
        if layer.visible:
            return layer.name
        return _("{name} (hidden)").format(name=layer.name)

    def _layer_description(self, layer: Layer) -> str:
        """The setup details shown below the layer name."""
        count = len(layer.all_workpieces)
        parts = ngettext("{n} part", "{n} parts", count).format(n=count)
        mode = _("Rotary") if layer.rotary_enabled else _("Flat")
        wcs = (
            layer.get_effective_wcs(self._machine)
            if self._machine is not None
            else layer.wcs
        )
        if wcs:
            return _("{mode} · {wcs} · {parts}").format(
                mode=mode, wcs=wcs, parts=parts
            )
        return _("{mode} · {parts}").format(mode=mode, parts=parts)

    def _rebuild_layer_selector(self, layers):
        child = self._layer_buttons.get_first_child()
        while child:
            next_child = child.get_next_sibling()
            self._layer_buttons.remove(child)
            child = next_child
        self._layer_dropdown = None

        dropdown = LayerDropdown()
        self._syncing_layers = True
        dropdown.set_layers(
            layers,
            [self._layer_display_name(layer) for layer in layers],
            [self._layer_description(layer) for layer in layers],
        )
        self._syncing_layers = False
        dropdown.set_hexpand(True)
        dropdown.set_tooltip_text(_("Active layer"))
        dropdown.connect("notify::selected", self._on_layer_dropdown_selected)
        context = Gtk.GestureClick()
        context.set_button(3)
        context.connect("pressed", self._on_layer_dropdown_context, dropdown)
        dropdown.add_controller(context)
        self._layer_buttons.append(dropdown)
        self._layer_dropdown = dropdown

    def _on_layer_dropdown_selected(self, dropdown, _pspec):
        if self._syncing_layers or self._doc is None:
            return
        layer = dropdown.get_selected_item()
        if isinstance(layer, LayerListItem):
            self._close_layer_settings()
            self.editor.layer.set_active_layer(layer.layer)

    def _on_layer_dropdown_context(self, gesture, n_press, x, y, dropdown):
        if self._doc is None or not self._doc.layers:
            return
        layer = self._doc.active_layer
        items: list[tuple[str, Callable[[], object]]] = [
            (
                _("Layer Settings…"),
                lambda: self._open_layer_settings(layer),
            ),
            (
                _("Delete Layer"),
                lambda: self.editor.layer.delete_layer(layer),
            ),
        ]
        show_row_menu(dropdown, items, x=x, y=y)

    def _on_add_layer_clicked(self, button):
        if self._doc is None:
            return
        self._close_layer_settings()
        self.editor.layer.add_layer_and_set_active()

    def _on_layer_settings_clicked(self, button):
        if self._doc is None or not self._doc.layers:
            return
        self._open_layer_settings(self._doc.active_layer)

    def _open_layer_settings(self, layer):
        if self._layer_settings_dialog is not None:
            self._layer_settings_dialog.present()
            return
        root = self.get_root()
        self._layer_settings_dialog = LayerSettingsDialog(
            layer=layer,
            transient_for=root if isinstance(root, Gtk.Window) else None,
            editor=self.editor,
        )
        self._layer_settings_dialog.connect(
            "close-request", self._on_layer_settings_close_requested
        )
        self._layer_settings_dialog.present()

    def _on_layer_settings_close_requested(self, dialog):
        """Forgets the dialog so the next open creates a fresh one.

        Gtk.Window has no "destroy" signal, so the reference must be
        dropped when the close request arrives; otherwise a later open
        presents an already destroyed window.
        """
        if self._layer_settings_dialog is dialog:
            self._layer_settings_dialog = None
        return False

    def _close_layer_settings(self):
        if self._layer_settings_dialog is not None:
            self._layer_settings_dialog.close()
            self._layer_settings_dialog = None

    # ── Selection ─────────────────────────────────────────────────

    def set_selected_items(self, items: list[DocItem]):
        """Highlights the given items in both trees."""
        selected_uids = {item.uid for item in items}
        if self._selected_ops_part is not None and selected_uids != {
            self._selected_ops_part[2].uid
        }:
            self._selected_ops_part = None
        self.parts_tree.set_selected_items(items)
        self.operations_tree.set_selected_items(items)

    def select_item(self, item: DocItem):
        """Activates the item's layer, selects it and reports it."""
        layer = self._layer_of(item)
        if layer is not None and self._doc is not None:
            self.editor.layer.set_active_layer(layer)
        if isinstance(item, Workflow):
            self.operations_tree.expand(item.uid)
        elif isinstance(item, Step) and isinstance(item.parent, Workflow):
            self.operations_tree.expand(item.parent.uid)
        self.set_selected_items([item])
        self.item_selected.send(self, item=item)

    def start_rename(self, uid: str) -> bool:
        """Starts inline renaming of a row in either pane."""
        return self.parts_tree.start_rename(
            uid
        ) or self.operations_tree.start_rename(uid)

    def show_page(self, name: str):
        """Keeps the legacy page API; both panes are always visible.

        ``"parts"`` expands the Parts pane. ``"operations"`` leaves the
        layout unchanged because the Operations pane is always shown.
        """
        if name == "parts":
            self.set_parts_pane_visible(True)

    # ── Tree callbacks ────────────────────────────────────────────

    def _on_selection_changed(self, sender, spec):
        if self._doc is None:
            return
        item = self._doc.find_descendant_by_uid(spec.uid)
        if item is None:
            return
        self._selected_ops_part = None
        if sender is self.operations_tree and spec.kind == "part":
            self._selected_ops_part = self.operations_tree.part_assignment(
                spec.uid
            )
        layer = self._layer_of(item)
        if (
            layer is not None
            and layer is not self._doc.active_layer
            and layer in self._doc.layers
        ):
            self.editor.layer.set_active_layer(layer)
        self.item_selected.send(self, item=item)

    def _on_rename_requested(self, sender, uid: str, name: str):
        if self._doc is None:
            return
        item = self._doc.find_descendant_by_uid(uid)
        if item is not None:
            self.editor.edit.rename_item(item, name)

    def _on_visibility_toggled(self, sender, item, on: bool):
        if isinstance(item, StockItem):
            self.editor.stock.toggle_stock_visibility(item)
        else:
            self.editor.edit.set_item_visibility(item, on)

    def _on_workflow_requested(self, sender, color: str):
        if self._doc is None or not self._doc.layers:
            return
        layer = self._doc.active_layer
        workflow = Workflow(
            _("Workflow {number}").format(number=len(layer.workflows) + 1)
        )
        workflow.set_color(color)
        self.editor.workflow.add_workflow(layer, workflow)
        self.select_item(workflow)

    def _on_workflow_visibility_toggled(
        self, sender, workflow: Workflow, visible: bool
    ):
        self.editor.edit.set_item_visibility(workflow, visible)

    def _on_workflow_enabled_toggled(
        self, sender, workflow: Workflow, enabled: bool
    ):
        self.editor.workflow.set_workflow_enabled(workflow, enabled)

    def _on_workflow_settings_requested(self, sender, workflow: Workflow):
        self._open_workflow_settings(workflow)

    def _open_workflow_settings(self, workflow: Workflow):
        if self._workflow_settings_dialog is not None:
            if self._workflow_settings_workflow is workflow:
                self._workflow_settings_dialog.present()
                return
            self._close_workflow_settings()
        root = self.get_root()
        dialog = WorkflowSettingsDialog(
            workflow=workflow,
            transient_for=root if isinstance(root, Gtk.Window) else None,
            editor=self.editor,
        )
        dialog.connect(
            "close-request", self._on_workflow_settings_close_requested
        )
        self._workflow_settings_dialog = dialog
        self._workflow_settings_workflow = workflow
        dialog.present()

    def _on_workflow_settings_close_requested(self, dialog):
        """Forgets the dialog so the next open creates a fresh one."""
        if self._workflow_settings_dialog is dialog:
            self._workflow_settings_dialog = None
            self._workflow_settings_workflow = None
        return False

    def _close_workflow_settings(self):
        if self._workflow_settings_dialog is not None:
            self._workflow_settings_dialog.close()
            self._workflow_settings_dialog = None
            self._workflow_settings_workflow = None

    def _on_workflow_parts_changed(
        self, sender, workflow: Workflow, workpiece_uids: list[str]
    ):
        self.editor.workflow.set_workflow_workpieces(workflow, workpiece_uids)

    def _on_step_parts_changed(
        self, sender, step: Step, workpiece_uids: list[str]
    ):
        self.editor.step.set_step_workpieces(step, workpiece_uids)

    def remove_selected_part_assignment(self) -> bool:
        """Removes the selected Operations part from its step/workflow.

        Returns True when the selection represented an assignment and
        was handled; returns False for ordinary item selections.
        """
        if self._selected_ops_part is None:
            return False
        workflow, step, workpiece = self._selected_ops_part
        if step is not None:
            uids = [uid for uid in step.workpiece_uids if uid != workpiece.uid]
            if uids == step.workpiece_uids:
                return False
            self.editor.step.set_step_workpieces(step, uids)
        else:
            uids = [
                uid for uid in workflow.workpiece_uids if uid != workpiece.uid
            ]
            if uids == workflow.workpiece_uids:
                return False
            self.editor.workflow.set_workflow_workpieces(
                workflow, uids, coalesce=False
            )
        self._selected_ops_part = None
        return True

    def _on_parts_drag_ended(self, sender):
        self.operations_tree.clear_drop_markers()

    def _on_workpiece_assignment_requested(
        self,
        sender,
        workflow: Workflow,
        step: Step | None,
        workpiece_uid: str,
    ):
        """Adds a dragged part to a workflow and/or step, undoably."""
        if self._doc is None:
            return
        workpiece = self._doc.find_descendant_by_uid(workpiece_uid)
        if not isinstance(workpiece, WorkPiece):
            return
        layer = workflow.layer
        if layer is None or workpiece.layer is not layer:
            return

        workflow_uids = list(workflow.workpiece_uids)
        step_uids = list(step.workpiece_uids) if step is not None else []
        workflow_missing = workpiece_uid not in workflow_uids
        step_missing = step is not None and workpiece_uid not in step_uids
        if not workflow_missing and not step_missing:
            return

        label = (
            _("Assign part to step")
            if step is not None
            else _("Assign part to workflow")
        )
        with self.editor.doc.history_manager.transaction(label):
            if workflow_missing:
                self.editor.workflow.set_workflow_workpieces(
                    workflow,
                    [*workflow_uids, workpiece_uid],
                    coalesce=False,
                )
            if step is not None and step_missing:
                self.editor.step.set_step_workpieces(
                    step, [*step_uids, workpiece_uid]
                )

    def _on_workflow_reorder_requested(
        self, sender, layer: Layer, workflows: list[Workflow]
    ):
        self.editor.workflow.reorder_workflows(layer, workflows)

    def _on_workflow_delete_requested(self, sender, workflow: Workflow):
        self.editor.workflow.delete_workflow(workflow)
        self.set_selected_items([])
        self.item_selected.send(self, item=None)

    def _on_step_settings_requested(self, sender, step: Step):
        root = self.get_root()
        StepSettingsDialog.present_for_step(
            self.editor,
            step,
            root if isinstance(root, Gtk.Window) else None,
        )

    def _on_step_delete_requested(self, sender, step: Step):
        self.editor.step.delete_step(step)
        self.set_selected_items([])
        self.item_selected.send(self, item=None)

    @staticmethod
    def _layer_of(item: DocItem) -> Layer | None:
        current = item
        while current is not None:
            if isinstance(current, Layer):
                return current
            current = current.parent
        return None
