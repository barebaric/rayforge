"""The document sidebar shown next to the canvas."""

from __future__ import annotations

from gettext import gettext as _
from typing import TYPE_CHECKING

from blinker import Signal
from gi.repository import Gtk

from ...core.doc import Doc
from ...core.item import DocItem
from ...core.setup import Setup
from ...core.step import Step
from ...core.stock import StockItem
from ...core.workflow import Workflow, default_workflow
from ...ui_gtk.doceditor.setup_settings_dialog import (
    SetupSettingsDialog,
)
from ...ui_gtk.doceditor.step_settings.dialog import StepSettingsDialog
from ...ui_gtk.doceditor.stock_properties_dialog import (
    StockPropertiesDialog,
)
from ...ui_gtk.doceditor.workflow_settings_dialog import (
    WorkflowSettingsDialog,
)
from .document_tree import DocumentTree
from .specs import uids_with_target_at

if TYPE_CHECKING:
    from ...doceditor.editor import DocEditor


class Sidebar(Gtk.Box):
    """The document tree with stock, parts, setups, and operations.

    Model edits go through the editor's undoable commands; the current
    selection is reported as a list of items via :attr:`item_selected`.
    """

    _MIN_WIDTH = 160
    _NATURAL_WIDTH = 240

    def __init__(self, editor: DocEditor):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.editor = editor
        self.item_selected = Signal()
        self.item_hovered = Signal()
        self.import_requested = Signal()

        self._doc: Doc | None = None
        self._setup_settings_dialog: SetupSettingsDialog | None = None
        self._stock_properties_dialog: StockPropertiesDialog | None = None
        self._workflow_settings_dialog: WorkflowSettingsDialog | None = None
        self._workflow_settings_workflow: Workflow | None = None
        self._selected_ops_target: (
            tuple[Workflow, Step | None, DocItem] | None
        ) = None
        self._paned: Gtk.Paned | None = None
        self._paned_position_handler = 0
        self._paned_max_position_handler = 0
        self._desired_width = 0
        self.connect("notify::parent", self._on_parent_changed)

        self.tree = DocumentTree()
        self.append(self.tree)

        self.tree.add_requested.connect(self._on_section_add_requested)
        self.tree.selection_changed.connect(self._on_selection_changed)
        self.tree.item_hovered.connect(self._on_item_hovered)
        self.tree.rename_requested.connect(self._on_rename_requested)
        self.tree.visibility_toggled.connect(self._on_visibility_toggled)
        self.tree.visibility_toggle_requested.connect(
            self._on_visibility_toggle_requested
        )
        self.tree.workflow_requested.connect(self._on_workflow_requested)
        self.tree.workflow_enabled_toggled.connect(
            self._on_workflow_enabled_toggled
        )
        self.tree.workflow_settings_requested.connect(
            self._on_workflow_settings_requested
        )
        self.tree.workflow_delete_requested.connect(
            self._on_workflow_delete_requested
        )
        self.tree.step_settings_requested.connect(
            self._on_step_settings_requested
        )
        self.tree.step_enabled_toggled.connect(self._on_step_enabled_toggled)
        self.tree.step_delete_requested.connect(self._on_step_delete_requested)
        self.tree.step_targets_changed.connect(self._on_step_targets_changed)
        self.tree.workflow_reorder_requested.connect(
            self._on_workflow_reorder_requested
        )
        self.tree.content_reorder_requested.connect(
            self._on_content_reorder_requested
        )
        self.tree.step_move_requested.connect(self._on_step_move_requested)
        self.tree.target_move_requested.connect(self._on_target_move_requested)
        self.tree.target_assignment_requested.connect(
            self._on_target_assignment_requested
        )
        self.tree.stock_settings_requested.connect(
            self._on_stock_settings_requested
        )
        self.tree.stock_enabled_toggled.connect(self._on_stock_enabled_toggled)
        self.tree.active_setup_requested.connect(
            self._on_active_setup_requested
        )
        self.tree.target_delete_requested.connect(
            self._on_target_delete_requested
        )
        self.tree.setup_settings_requested.connect(
            self._on_setup_settings_requested
        )
        self.tree.setup_delete_requested.connect(
            self._on_setup_delete_requested
        )

    def do_measure(self, orientation, for_size):
        minimum, natural, min_baseline, nat_baseline = super().do_measure(
            orientation, for_size
        )
        if orientation == Gtk.Orientation.HORIZONTAL:
            minimum = min(minimum, self._MIN_WIDTH)
            natural = max(natural, self._NATURAL_WIDTH)
        return minimum, natural, min_baseline, nat_baseline

    def _on_parent_changed(self, *_args):
        parent = self.get_parent()
        if parent is self._paned:
            return
        if self._paned is not None:
            if self._paned_position_handler:
                self._paned.disconnect(self._paned_position_handler)
            if self._paned_max_position_handler:
                self._paned.disconnect(self._paned_max_position_handler)
        self._paned = parent if isinstance(parent, Gtk.Paned) else None
        self._paned_position_handler = 0
        self._paned_max_position_handler = 0
        if self._paned is None:
            return
        self._paned.set_shrink_start_child(True)
        self._paned_position_handler = self._paned.connect(
            "notify::position", self._on_paned_position_changed
        )
        self._paned_max_position_handler = self._paned.connect(
            "notify::max-position", self._on_paned_max_position_changed
        )

    def _on_paned_position_changed(self, paned, _pspec):
        if not self.get_visible():
            return
        position = paned.get_position()
        if position <= 0:
            return
        max_position = paned.get_property("max-position")
        if max_position is not None and position >= max_position:
            return
        self._desired_width = position

    def _on_paned_max_position_changed(self, paned, _pspec):
        if not self.get_visible():
            return
        wanted = self._desired_width
        max_position = paned.get_property("max-position")
        if (
            wanted > 0
            and max_position is not None
            and paned.get_position() < wanted
            and max_position >= wanted
        ):
            paned.set_position(wanted)

    # ── Document ──────────────────────────────────────────────────

    def set_doc(self, doc: Doc | None):
        if self._doc is doc:
            return
        self._close_workflow_settings()
        self._close_setup_settings()
        self._close_stock_properties()
        self._doc = doc
        self.tree.set_doc(doc)
        self._selected_ops_part = None

    def do_destroy(self):
        self._close_setup_settings()
        self._close_stock_properties()
        self._close_workflow_settings()
        self._doc = None

    def refresh(self):
        """Rebuilds the tree from the document."""
        self.tree.refresh()

    # ── Section actions ───────────────────────────────────────────

    def _on_section_add_requested(self, sender, section: str):
        if self._doc is None:
            return
        self.tree.expand_section(section)
        if section == "stock":
            self.editor.stock.add_stock()
        elif section == "parts":
            self.import_requested.send(self)
        elif section == "setups":
            self._close_setup_settings()
            setup = self.editor.setup.add_setup()
            self._open_setup_settings(setup)
        elif section == "operations":
            color = self.editor.workflow.next_unused_color()
            self._on_workflow_requested(sender, color)

    # ── Setup actions ─────────────────────────────────────────────

    def _on_setup_settings_requested(self, sender, setup: Setup):
        self._open_setup_settings(setup)

    def _on_active_setup_requested(self, sender, setup: Setup):
        self.editor.setup.set_active_setup(setup)

    def _open_setup_settings(self, setup: Setup):
        if self._setup_settings_dialog is not None:
            if self._setup_settings_dialog.setup is setup:
                self._setup_settings_dialog.present()
                return
            self._close_setup_settings()
        root = self.get_root()
        self._setup_settings_dialog = SetupSettingsDialog(
            setup=setup,
            transient_for=root if isinstance(root, Gtk.Window) else None,
            editor=self.editor,
        )
        self._setup_settings_dialog.connect(
            "close-request", self._on_setup_settings_close_requested
        )
        self._setup_settings_dialog.present()

    def _on_setup_settings_close_requested(self, dialog):
        if self._setup_settings_dialog is dialog:
            self._setup_settings_dialog = None
        return False

    def _close_setup_settings(self):
        if self._setup_settings_dialog is not None:
            self._setup_settings_dialog.close()
            self._setup_settings_dialog = None

    def _on_setup_delete_requested(self, sender, setup: Setup):
        if not self.editor.setup.delete_setup(setup):
            return
        self.set_selected_items([])
        self.item_selected.send(self, items=[])

    # ── Stock actions ─────────────────────────────────────────────

    def _on_stock_settings_requested(self, sender, stock: StockItem):
        self._open_stock_properties(stock)

    def _on_stock_enabled_toggled(
        self, sender, stock: StockItem, enabled: bool
    ):
        self.editor.stock.set_stock_enabled(stock, enabled)

    def _open_stock_properties(self, stock: StockItem):
        if self._stock_properties_dialog is not None:
            if self._stock_properties_dialog.stock_item is stock:
                self._stock_properties_dialog.present()
                return
            self._close_stock_properties()
        root = self.get_root()
        self._stock_properties_dialog = StockPropertiesDialog(
            root if isinstance(root, Gtk.Window) else None,
            stock,
            self.editor,
        )
        self._stock_properties_dialog.connect(
            "close-request", self._on_stock_properties_close_requested
        )
        self._stock_properties_dialog.present()

    def _on_stock_properties_close_requested(self, dialog):
        if self._stock_properties_dialog is dialog:
            self._stock_properties_dialog = None
        return False

    def _close_stock_properties(self):
        if self._stock_properties_dialog is not None:
            self._stock_properties_dialog.close()
            self._stock_properties_dialog = None

    # ── Selection ─────────────────────────────────────────────────

    def set_selected_items(self, items: list[DocItem]):
        """Highlights the given items in the tree."""
        selected_uids = {item.uid for item in items}
        if self._selected_ops_target is not None and selected_uids != {
            self._selected_ops_target[2].uid
        }:
            self._selected_ops_target = None
        self.tree.set_selected_items(items)

    def select_item(self, item: DocItem):
        """Selects the item and reports it."""
        if isinstance(item, Workflow):
            self.tree.expand(item.uid)
        elif isinstance(item, Step) and isinstance(item.parent, Workflow):
            self.tree.expand(item.parent.uid)
        self.set_selected_items([item])
        self.item_selected.send(self, items=[item])

    def start_rename(self, uid: str) -> bool:
        """Starts inline renaming of a row."""
        return self.tree.start_rename(uid)

    def show_page(self, name: str):
        """Keeps the legacy page API; the single tree always shows all."""
        return

    # ── Tree callbacks ────────────────────────────────────────────

    def _on_selection_changed(self, sender, specs):
        if self._doc is None:
            return
        items: list[DocItem] = []
        for spec in specs:
            item = self._doc.find_descendant_by_uid(spec.uid)
            if item is not None:
                items.append(item)
        self._selected_ops_target = None
        if len(specs) == 1 and specs[0].kind == "target":
            # Resolve through the selected spec, not by uid: the same
            # target is listed under every step that targets it, and
            # a uid lookup would return whichever row comes first.
            self._selected_ops_target = self.tree.target_assignment(specs[0])
        self.item_selected.send(self, items=items)

    def _on_item_hovered(self, sender, item):
        self.item_hovered.send(self, item=item)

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

    def _on_visibility_toggle_requested(
        self, sender, items: list[DocItem], visible: bool
    ):
        with self.editor.doc.history_manager.transaction(
            _("Toggle visibility")
        ):
            for item in items:
                self.editor.edit.set_item_visibility(item, visible)

    def _on_workflow_requested(self, sender, color: str):
        if self._doc is None:
            return
        setup = self._doc.active_setup
        if setup is None:
            return
        workflow = default_workflow(self._doc.next_workflow_name())
        workflow.set_color(color)
        self.editor.workflow.add_workflow(setup, workflow)
        self.select_item(workflow)
        self._open_workflow_settings(workflow)

    def _on_workflow_enabled_toggled(
        self, sender, workflow: Workflow, enabled: bool
    ):
        self.editor.workflow.set_workflow_enabled(workflow, enabled)

    def _on_step_enabled_toggled(self, sender, step, enabled: bool):
        self.editor.step.set_step_enabled(step, enabled)

    def _on_workflow_settings_requested(self, sender, workflow: Workflow):
        self._open_workflow_settings(workflow)

    def open_workflow_settings(
        self, workflow: Workflow
    ) -> WorkflowSettingsDialog:
        """Opens and returns the workflow settings dialog."""
        return self._open_workflow_settings(workflow)

    def _open_workflow_settings(
        self, workflow: Workflow
    ) -> WorkflowSettingsDialog:
        if self._workflow_settings_dialog is not None:
            if self._workflow_settings_workflow is workflow:
                self._workflow_settings_dialog.present()
                return self._workflow_settings_dialog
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
        dialog.deleted.connect(self._on_workflow_settings_deleted)
        self._workflow_settings_dialog = dialog
        self._workflow_settings_workflow = workflow
        dialog.present()
        return dialog

    def _on_workflow_settings_close_requested(self, dialog):
        if self._workflow_settings_dialog is dialog:
            self._workflow_settings_dialog = None
            self._workflow_settings_workflow = None
        return False

    def _on_workflow_settings_deleted(self, dialog):
        if self._workflow_settings_dialog is dialog:
            self.set_selected_items([])
            self.item_selected.send(self, items=[])

    def _close_workflow_settings(self):
        if self._workflow_settings_dialog is not None:
            self._workflow_settings_dialog.close()
            self._workflow_settings_dialog = None
            self._workflow_settings_workflow = None

    def _on_step_targets_changed(
        self, sender, step: Step, target_uids: list[str]
    ):
        self.editor.step.set_step_targets(step, target_uids)

    def _on_target_move_requested(
        self,
        sender,
        target_uid: str,
        source_step_uid: str | None,
        target_step_uid: str,
        before_target_uid: str | None,
    ):
        """Moves a target to a position in a step, undoably.

        Within one step this is a reorder. Across steps the target
        leaves the old list and joins the new one in one transaction,
        because dropping it is one gesture: either both happen or
        neither does. A request without a source step places a target
        that ran in no step into one, which only adds to the target
        list.
        """
        if self._doc is None:
            return
        source = next(
            (
                item
                for workflow in self._doc.workflows
                for item in workflow.steps
                if item.uid == source_step_uid
            ),
            None,
        )
        target = next(
            (
                item
                for workflow in self._doc.workflows
                for item in workflow.steps
                if item.uid == target_step_uid
            ),
            None,
        )
        if target is None:
            return
        uids = uids_with_target_at(
            target.target_uids, target_uid, before_target_uid
        )
        if source is None or source is target:
            label = _("Move target")
        else:
            label = _("Move target to step")
        if uids == target.target_uids:
            return
        with self._doc.history_manager.transaction(label):
            if source is not None and source is not target:
                self.editor.step.set_step_targets(
                    source,
                    [uid for uid in source.target_uids if uid != target_uid],
                )
            self.editor.step.set_step_targets(target, uids)

    def _on_target_delete_requested(self, sender, target: DocItem):
        self._selected_ops_target = None
        self.editor.edit.remove_items([target])
        self.set_selected_items([])
        self.item_selected.send(self, items=[])

    def remove_selected_target_assignment(self) -> bool:
        """Removes the selected operation target from its assignment.

        Returns True when the selection represented an assignment and
        was handled; returns False for ordinary item selections.
        """
        if self._selected_ops_target is None:
            return False
        workflow, step, target = self._selected_ops_target
        if step is not None:
            uids = [uid for uid in step.target_uids if uid != target.uid]
            if uids == step.target_uids:
                return False
            self.editor.step.set_step_targets(step, uids)
        else:
            changed = False
            for step in workflow.steps:
                uids = [uid for uid in step.target_uids if uid != target.uid]
                if uids == step.target_uids:
                    continue
                self.editor.step.set_step_targets(step, uids)
                changed = True
            if not changed:
                return False
        self._selected_ops_target = None
        return True

    def _on_target_assignment_requested(
        self,
        sender,
        workflow: Workflow,
        step: Step | None,
        target_uid: str,
        before_target_uid: str | None = None,
    ):
        """Adds a dragged target to a workflow's step(s), undoably.

        ``before_target_uid`` is the target the drop landed in front
        of, so a group dropped among a step's targets joins at that
        position instead of at the end. Only the step that owns the
        list can honour it; a workflow hands the target to every step,
        each of which appends.
        """
        steps = [step] if step is not None else workflow.steps
        missing = [
            item
            for item in steps
            if item is not None
            and item.needs_workpieces
            and target_uid not in item.target_uids
        ]
        if not missing:
            return
        label = (
            _("Assign target to step")
            if step is not None
            else _("Assign target to workflow")
        )
        with self.editor.doc.history_manager.transaction(label):
            for item in missing:
                if item is step:
                    uids = uids_with_target_at(
                        list(item.target_uids),
                        target_uid,
                        before_target_uid,
                    )
                else:
                    uids = [*item.target_uids, target_uid]
                self.editor.step.set_step_targets(item, uids)

    def _on_workflow_reorder_requested(
        self,
        sender,
        source_uid: str,
        before_uid: str | None,
    ):
        """Places a dragged workflow in front of a neighbouring one."""
        if self._doc is None:
            return
        source = next(
            (w for w in self._doc.workflows if w.uid == source_uid), None
        )
        if source is None:
            return
        order = [w for w in self._doc.workflows if w is not source]
        if before_uid is None:
            order.append(source)
        else:
            anchor = next((w for w in order if w.uid == before_uid), None)
            if anchor is None:
                return
            order.insert(order.index(anchor), source)
        self.editor.workflow.reorder_workflows(order)

    def _on_content_reorder_requested(
        self,
        sender,
        source_uid: str,
        before_uid: str | None,
        parent_uid: str | None = None,
    ):
        """Moves a part in the Parts list, undoably.

        ``parent_uid`` names a group the part joins. Without one the
        move is a reorder where it already lives; a ``parent_uid`` that
        names no item is a section, whose list is the document's own,
        and the part moves to the top level.
        """
        if self._doc is None:
            return
        source = self._doc.find_descendant_by_uid(source_uid)
        if source is None:
            return
        before = (
            None
            if before_uid is None
            else self._doc.find_descendant_by_uid(before_uid)
        )
        parent = (
            None
            if parent_uid is None
            else self._doc.find_descendant_by_uid(parent_uid)
        )
        self.editor.edit.reorder_content_items(
            source,
            before,
            parent,
            to_root=parent_uid is not None and parent is None,
        )

    def _on_step_move_requested(
        self,
        sender,
        step_uid: str,
        target_workflow_uid: str | None = None,
        before_step_uid: str | None = None,
    ):
        """Moves a step into a workflow, before another step or at the end.

        The request names either a neighbouring step (the row it was
        dropped on) or a workflow (a row it was dropped on directly). The
        owning workflow comes from whichever of those was given.
        """
        doc = self._doc
        if doc is None:
            return
        steps = {
            item.uid: item
            for workflow in doc.workflows
            for item in workflow.steps
        }
        step = steps.get(step_uid)
        if step is None:
            return
        anchor = steps.get(before_step_uid) if before_step_uid else None
        workflow = anchor.workflow if anchor is not None else None
        before = anchor
        if workflow is None and target_workflow_uid is not None:
            workflow = next(
                (w for w in doc.workflows if w.uid == target_workflow_uid),
                None,
            )
        if workflow is None:
            return
        self.editor.step.move_step(step, workflow, before)

    def _on_workflow_delete_requested(self, sender, workflow: Workflow):
        self.editor.workflow.delete_workflow(workflow)
        self.set_selected_items([])
        self.item_selected.send(self, items=[])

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
        self.item_selected.send(self, items=[])
