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
from ...core.workflow import Workflow
from ...core.workpiece import WorkPiece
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

if TYPE_CHECKING:
    from ...doceditor.editor import DocEditor


def uids_with_part_at(
    uids: list[str],
    workpiece_uid: str,
    before_uid: str | None,
) -> list[str]:
    """*uids* with *workpiece_uid* placed in front of *before_uid*.

    The part leaves its old position first, so moving a part forward
    in the list lands where the user pointed rather than one short.
    An anchor that is not in the list appends, which is what a drop
    below the last part means.
    """
    rest = [uid for uid in uids if uid != workpiece_uid]
    if before_uid is None:
        rest.append(workpiece_uid)
    else:
        index = rest.index(before_uid) if before_uid in rest else len(rest)
        rest.insert(index, workpiece_uid)
    return rest


class Sidebar(Gtk.Box):
    """The document tree with stock, parts, setups, and operations.

    Model edits go through the editor's undoable commands; the current
    selection is reported as a list of items via :attr:`item_selected`.
    """

    def __init__(self, editor: DocEditor):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.editor = editor
        self.item_selected = Signal()
        self.group_hovered = Signal()
        self.import_requested = Signal()

        self._doc: Doc | None = None
        self._setup_settings_dialog: SetupSettingsDialog | None = None
        self._stock_properties_dialog: StockPropertiesDialog | None = None
        self._workflow_settings_dialog: WorkflowSettingsDialog | None = None
        self._workflow_settings_workflow: Workflow | None = None
        self._selected_ops_part: (
            tuple[Workflow, Step | None, WorkPiece] | None
        ) = None
        self._selected_ops_part = None

        self.tree = DocumentTree()
        self.append(self.tree)

        self.tree.add_requested.connect(self._on_section_add_requested)
        self.tree.selection_changed.connect(self._on_selection_changed)
        self.tree.group_hovered.connect(self._on_group_hovered)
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
        self.tree.step_parts_changed.connect(self._on_step_parts_changed)
        self.tree.workflow_reorder_requested.connect(
            self._on_workflow_reorder_requested
        )
        self.tree.content_reorder_requested.connect(
            self._on_content_reorder_requested
        )
        self.tree.step_move_requested.connect(self._on_step_move_requested)
        self.tree.part_move_requested.connect(self._on_part_move_requested)
        self.tree.workpiece_assignment_requested.connect(
            self._on_workpiece_assignment_requested
        )
        self.tree.stock_settings_requested.connect(
            self._on_stock_settings_requested
        )
        self.tree.stock_enabled_toggled.connect(self._on_stock_enabled_toggled)
        self.tree.active_setup_requested.connect(
            self._on_active_setup_requested
        )
        self.tree.part_delete_requested.connect(self._on_part_delete_requested)
        self.tree.setup_settings_requested.connect(
            self._on_setup_settings_requested
        )
        self.tree.setup_delete_requested.connect(
            self._on_setup_delete_requested
        )

        self.set_size_request(240, -1)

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
        if self._selected_ops_part is not None and selected_uids != {
            self._selected_ops_part[2].uid
        }:
            self._selected_ops_part = None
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
        self._selected_ops_part = None
        if len(specs) == 1 and specs[0].kind == "part":
            # Resolve through the selected spec, not by uid: the same
            # workpiece is listed under every step that targets it, and
            # a uid lookup would return whichever row comes first.
            self._selected_ops_part = self.tree.part_assignment(specs[0])
        self.item_selected.send(self, items=items)

    def _on_group_hovered(self, sender, group):
        self.group_hovered.send(self, group=group)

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
        workflow = Workflow(
            _("Workflow {number}").format(number=len(self._doc.workflows) + 1)
        )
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

    def _on_step_parts_changed(
        self, sender, step: Step, workpiece_uids: list[str]
    ):
        self.editor.step.set_step_workpieces(step, workpiece_uids)

    def _on_part_move_requested(
        self,
        sender,
        workpiece_uid: str,
        source_step_uid: str | None,
        target_step_uid: str,
        before_workpiece_uid: str | None,
    ):
        """Moves a part to a position in a step, undoably.

        Within one step this is a reorder. Across steps the part leaves
        the old list and joins the new one in one transaction, because
        dropping it is one gesture: either both happen or neither does.
        A request without a source step places a part that ran in no
        step into one, which only adds to the target list.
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
        uids = uids_with_part_at(
            target.workpiece_uids, workpiece_uid, before_workpiece_uid
        )
        if source is None or source is target:
            label = _("Move part")
        else:
            label = _("Move part to step")
        if uids == target.workpiece_uids:
            return
        with self._doc.history_manager.transaction(label):
            if source is not None and source is not target:
                self.editor.step.set_step_workpieces(
                    source,
                    [
                        uid
                        for uid in source.workpiece_uids
                        if uid != workpiece_uid
                    ],
                )
            self.editor.step.set_step_workpieces(target, uids)

    def _on_part_delete_requested(self, sender, workpiece: WorkPiece):
        self._selected_ops_part = None
        self.editor.edit.remove_items([workpiece])
        self.set_selected_items([])
        self.item_selected.send(self, items=[])

    def remove_selected_part_assignment(self) -> bool:
        """Removes the selected operation part from its step assignment.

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
            changed = False
            for target in workflow.steps:
                uids = [
                    uid
                    for uid in target.workpiece_uids
                    if uid != workpiece.uid
                ]
                if uids == target.workpiece_uids:
                    continue
                self.editor.step.set_step_workpieces(target, uids)
                changed = True
            if not changed:
                return False
        self._selected_ops_part = None
        return True

    def _on_workpiece_assignment_requested(
        self,
        sender,
        workflow: Workflow,
        step: Step | None,
        workpiece_uid: str,
    ):
        """Adds a dragged part to a workflow's step(s), undoably."""
        targets = [step] if step is not None else workflow.steps
        missing = [
            target
            for target in targets
            if target is not None
            and target.needs_workpieces
            and workpiece_uid not in target.workpiece_uids
        ]
        if not missing:
            return
        label = (
            _("Assign part to step")
            if step is not None
            else _("Assign part to workflow")
        )
        with self.editor.doc.history_manager.transaction(label):
            for target in missing:
                self.editor.step.set_step_workpieces(
                    target, [*target.workpiece_uids, workpiece_uid]
                )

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
