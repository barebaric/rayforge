"""The document tree with setups, stock, parts, and operations.

The tree is a thin coordinator over four collaborators:

- :class:`~rayforge.doceditor.tree.rows.RowBuilder` turns the document
  into a flat list of rows
- :class:`~rayforge.doceditor.tree.expansion.ExpansionState` remembers
  which rows are folded
- :class:`~rayforge.doceditor.tree.selection.SelectionState` owns the
  selection and the anchor a Shift-click extends from
- :class:`~rayforge.doceditor.tree.drag_drop.DragController` wires drag
  sources and drop targets

It also translates row gestures into the request signals the
:class:`~rayforge.doceditor.tree.sidebar.Sidebar` acts on. It never
mutates the document itself: every gesture becomes a signal, and the
sidebar turns that into an undoable command.
"""

from __future__ import annotations

from gettext import gettext as _

from blinker import Signal
from gi.repository import Gio, Gtk

from ...core.doc import Doc
from ...core.group import Group
from ...core.item import DocItem, VisibleMixin
from ...core.step import Step
from ...core.stock import StockItem
from ...core.workflow import Workflow
from ...core.workpiece import WorkPiece
from .add_workflow_button import WorkflowBar
from .drag_drop import DragController
from .expansion import ExpansionState
from .menus import (
    part_items,
    setup_items,
    step_items,
    stock_items,
    workflow_items,
)
from .node import NodeRow, show_row_menu
from .part_node import PartNode
from .rows import RowBuilder
from .selection import SelectionState
from .specs import NodeSpec
from .step_node import StepNode
from .stock_node import StockNode
from .tree import TreeWidget


class DocumentTree(Gtk.Box):
    """Shows the whole document in one tree.

    Sections appear in order: stock, parts, setups, and operations.
    Sections, groups, workflows, and steps are foldable. Workflows and
    steps start unfolded; workflows are globally ordered, while parts
    and stock are document-global.
    """

    def __init__(self):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.selection_changed = Signal()
        self.group_hovered = Signal()
        self.add_requested = Signal()
        self.rename_requested = Signal()
        self.visibility_toggled = Signal()
        self.visibility_toggle_requested = Signal()
        self.workflow_requested = Signal()
        self.workflow_enabled_toggled = Signal()
        self.workflow_settings_requested = Signal()
        self.workflow_delete_requested = Signal()
        self.step_settings_requested = Signal()
        self.step_enabled_toggled = Signal()
        self.step_delete_requested = Signal()
        self.step_parts_changed = Signal()
        self.step_part_moved = Signal()
        self.workflow_reorder_requested = Signal()
        self.workpiece_assignment_requested = Signal()
        self.stock_settings_requested = Signal()
        self.stock_enabled_toggled = Signal()
        self.active_setup_requested = Signal()
        self.part_delete_requested = Signal()
        self.setup_settings_requested = Signal()
        self.setup_delete_requested = Signal()

        self._doc: Doc | None = None
        self._expansion = ExpansionState()
        self._selection = SelectionState()
        self._tree = TreeWidget()
        self._drag = DragController(self)
        self._bar = WorkflowBar()
        self._bar.workflow_requested.connect(self._on_workflow_requested)
        self.append(self._tree)
        self._install_visibility_shortcut()

    # ── Collaborator access ───────────────────────────────────────

    @property
    def doc(self) -> Doc | None:
        return self._doc

    @property
    def tree_widget(self) -> TreeWidget:
        return self._tree

    # ── Visibility shortcut ───────────────────────────────────────

    def _install_visibility_shortcut(self):
        """Binds Space to toggling the selected items' visibility.

        The controller's local scope keeps the shortcut inside the tree,
        so Space still pans the canvas when the canvas has focus.
        """
        self._visibility_action = Gio.SimpleAction.new(
            "toggle-visibility", None
        )
        self._visibility_action.set_enabled(False)
        self._visibility_action.connect("activate", self._on_visibility_action)
        actions = Gio.SimpleActionGroup()
        actions.add_action(self._visibility_action)
        self.insert_action_group("tree", actions)

        controller = Gtk.ShortcutController()
        controller.set_scope(Gtk.ShortcutScope.LOCAL)
        controller.add_shortcut(
            Gtk.Shortcut.new(
                Gtk.ShortcutTrigger.parse_string("space"),
                Gtk.NamedAction.new("tree.toggle-visibility"),
            )
        )
        self.add_controller(controller)

    def _on_visibility_action(self, action, param):
        items = self._selected_visibility_items()
        if not items:
            return
        visible = not any(item.visible for item in items)
        self.visibility_toggle_requested.send(
            self, items=items, visible=visible
        )

    # ── Document lifecycle ────────────────────────────────────────

    def set_doc(self, doc: Doc | None):
        if self._doc is doc:
            return
        if self._doc is not None:
            self._disconnect(self._doc)
        self._doc = doc
        if doc is not None:
            self._connect(doc)
        self._selection.clear()
        self.refresh()

    def do_destroy(self):
        if self._doc is not None:
            self._disconnect(self._doc)
            self._doc = None

    def _connect(self, doc: Doc):
        doc.descendant_added.connect(self._on_doc_changed)
        doc.descendant_removed.connect(self._on_doc_changed)
        doc.descendant_updated.connect(self._on_doc_changed)
        doc.descendant_renamed.connect(self._on_doc_changed)
        doc.updated.connect(self._on_doc_changed)

    def _disconnect(self, doc: Doc):
        doc.descendant_added.disconnect(self._on_doc_changed)
        doc.descendant_removed.disconnect(self._on_doc_changed)
        doc.descendant_updated.disconnect(self._on_doc_changed)
        doc.descendant_renamed.disconnect(self._on_doc_changed)
        doc.updated.disconnect(self._on_doc_changed)

    def _on_doc_changed(self, sender, **kwargs):
        self.refresh()

    # ── Expansion ─────────────────────────────────────────────────

    def expand(self, uid: str):
        """Expands the row with the given uid and refreshes."""
        kind = self._kind_of_uid(uid)
        if kind is not None:
            self._expansion.expand(uid)
        self.refresh()

    def _kind_of_uid(self, uid: str) -> str | None:
        """The row kind a uid belongs to, when the document has it."""
        doc = self._doc
        if doc is None:
            return None
        for workflow in doc.workflows:
            if workflow.uid == uid:
                return "workflow"
            for step in workflow.steps:
                if step.uid == uid:
                    return "step"
        return _content_kind(doc.find_descendant_by_uid(uid))

    def expand_section(self, name: str):
        """Expands a top-level section and refreshes."""
        if self._expansion.expand(name):
            self.refresh()

    def on_twisty_toggled(self, spec: NodeSpec):
        self._expansion.toggle(spec.kind, _expansion_key(spec))
        self.refresh()

    # ── Refresh ───────────────────────────────────────────────────

    def refresh(self):
        if self._doc is None:
            self._tree.show([])
            self._update_visibility_action()
            return
        existing = {row.spec.key: row for row in self._tree.rows()}
        builder = RowBuilder(
            self._expansion,
            sorted(self._selection.uids),
            self,
            reuse=existing.get,
        )
        rows = builder.build(self._doc)
        created = self._tree.reconcile(rows, tail=self._bar)
        self._drag.install(list(created))
        self.refresh_quick_colors()
        self._update_visibility_action()

    def _update_visibility_action(self):
        """Enables Space only while items with an eye toggle are selected."""
        self._visibility_action.set_enabled(
            bool(self._selected_visibility_items())
        )

    def _on_workflow_requested(self, bar, color: str):
        self.workflow_requested.send(self, color=color)

    def on_section_add(self, spec: NodeSpec):
        """Reports a section's add button press."""
        if spec.section is not None:
            self.add_requested.send(self, section=spec.section)

    def on_setup_activated(self, spec: NodeSpec):
        """Reports a setup row's active checkbox."""
        setup = self.setup_by_uid(spec.uid)
        if setup is not None:
            self.active_setup_requested.send(self, setup=setup)

    def refresh_quick_colors(self):
        """Excludes the document's workflow colors from the quick bar."""
        if self._doc is not None:
            self._bar.set_used_colors(
                {workflow.color for workflow in self._doc.workflows}
            )
        else:
            self._bar.set_used_colors(set())

    # ── Selection and activation ──────────────────────────────────

    def set_selected_items(self, items: list[DocItem]):
        """Highlights the given model items, expanding their ancestors."""
        self._selection.anchor = (
            self._anchor_key(items[0].uid) if items else None
        )
        if not self._selection.set_uids(item.uid for item in items):
            return
        self._apply_selection()

    def _anchor_key(self, uid: str) -> tuple[str, str, str | None] | None:
        """The row key a Shift-click should extend from for *uid*.

        The canvas selects items rather than rows, so the anchor is
        whichever row currently represents the item. A row that cannot
        join a range leaves no anchor.
        """
        row = self._tree.find_row(uid)
        if row is None or not row.spec.multi_selectable:
            return None
        return row.spec.key

    def _apply_selection(self):
        for row in self._tree.rows():
            row.set_selected(row.spec.uid in self._selection.uids)
        self._update_visibility_action()

    def _selected_visibility_items(self) -> list[VisibleMixin]:
        """The selected items whose rows have a visibility toggle."""
        if self._doc is None:
            return []
        items: list[VisibleMixin] = []
        for spec in self._selected_specs():
            if not spec.eye:
                continue
            item = self._doc.find_descendant_by_uid(spec.uid)
            if isinstance(item, VisibleMixin):
                items.append(item)
        return items

    def on_row_hover(self, spec: NodeSpec, hovered: bool):
        """Reports a hovered group row so the canvas can outline it."""
        if spec.kind != "group":
            return
        item = self.find_item(spec.uid)
        self.group_hovered.send(
            self,
            group=item if hovered and item is not None else None,
        )

    def _selected_specs(
        self, clicked: NodeSpec | None = None
    ) -> list[NodeSpec]:
        """The specs of the selected rows, in the order they are shown.

        ``clicked`` is the row that was activated. It takes precedence over
        the first visible row with the same uid, so a part row under a step
        keeps its step assignment even when the same part is also listed
        under Parts.
        """
        specs: list[NodeSpec] = []
        seen: set[str] = set()
        for row in self._tree.rows():
            uid = row.spec.uid
            if uid not in self._selection.uids or uid in seen:
                continue
            seen.add(uid)
            if clicked is not None and clicked.uid == uid:
                specs.append(clicked)
            else:
                specs.append(row.spec)
        return specs

    def on_row_activated(
        self,
        spec: NodeSpec,
        row: NodeRow | None = None,
        extend: bool = False,
        toggle: bool = False,
    ):
        """Updates the selection for a plain, Shift, or Ctrl click.

        Shift replaces the selection with the range from the anchor; Ctrl
        toggles a single row; Ctrl+Shift adds the range to the selection.
        """
        if not spec.selectable:
            return
        self._selection.select(
            spec,
            extend=extend,
            toggle=toggle,
            rows=[item.spec for item in self._tree.rows()],
            multi_selectable=lambda candidate: candidate.multi_selectable,
        )
        self._apply_selection()
        self.selection_changed.send(self, specs=self._selected_specs(spec))

    def on_row_double_clicked(
        self,
        spec: NodeSpec,
        row: NodeRow | None = None,
        extend: bool = False,
        toggle: bool = False,
    ):
        self.on_row_activated(spec, row=row, extend=extend, toggle=toggle)
        if spec.kind == "setup":
            setup = self.setup_by_uid(spec.uid)
            if setup is not None:
                self.setup_settings_requested.send(self, setup=setup)
        elif spec.kind == "workflow":
            workflow = self.workflow_by_uid(spec.uid)
            if workflow is not None:
                self.workflow_settings_requested.send(self, workflow=workflow)
        elif spec.kind == "step":
            step = self.step_by_uid(spec.uid)
            if step is not None:
                self.step_settings_requested.send(self, step=step)
        elif spec.kind == "stock":
            stock = self.find_item(spec.uid)
            if isinstance(stock, StockItem):
                self.stock_settings_requested.send(self, stock=stock)

    def on_row_renamed(self, spec: NodeSpec, name: str):
        self.rename_requested.send(self, uid=spec.uid, name=name)

    def on_eye_toggled(self, spec: NodeSpec):
        item = self.find_item(spec.uid)
        if item is not None:
            self.visibility_toggled.send(self, item=item, on=not spec.on)

    # ── Context menus ─────────────────────────────────────────────

    def on_row_context_menu(
        self, spec: NodeSpec, row: NodeRow, x: float, y: float
    ):
        if spec.kind == "setup":
            setup = self.setup_by_uid(spec.uid)
            if setup is not None:
                show_row_menu(row, setup_items(self, setup), x=x, y=y)
            return
        if spec.kind == "workflow":
            workflow = self.workflow_by_uid(spec.uid)
            if workflow is not None:
                show_row_menu(row, workflow_items(self, workflow), x=x, y=y)
            return
        if isinstance(row, StepNode):
            show_row_menu(row, step_items(self, row.step), x=x, y=y)
            return
        if isinstance(row, PartNode):
            show_row_menu(row, part_items(self, spec, row), x=x, y=y)
            return
        if isinstance(row, StockNode):
            stock = self.find_item(spec.uid)
            if isinstance(stock, StockItem):
                show_row_menu(row, stock_items(self, stock), x=x, y=y)
            return
        show_row_menu(
            row,
            [(_("Rename"), lambda: self.start_rename(spec.uid))],
            x=x,
            y=y,
        )

    # ── Model lookups ─────────────────────────────────────────────

    def find_item(self, uid: str) -> DocItem | None:
        """The document item with the given uid, if the tree is bound."""
        if self._doc is None:
            return None
        return self._doc.find_descendant_by_uid(uid)

    def setup_by_uid(self, uid: str):
        if self._doc is None:
            return None
        for setup in self._doc.setups:
            if setup.uid == uid:
                return setup
        return None

    def workflow_by_uid(self, uid: str) -> Workflow | None:
        if self._doc is None:
            return None
        for workflow in self._doc.workflows:
            if workflow.uid == uid:
                return workflow
        return None

    def step_by_uid(self, uid: str) -> Step | None:
        if self._doc is None:
            return None
        for workflow in self._doc.workflows:
            for step in workflow.steps:
                if step.uid == uid:
                    return step
        return None

    def find_part_row(self, uid: str) -> PartNode | None:
        """Returns the operation part row with the given uid, or None."""
        for row in self._tree.rows():
            if isinstance(row, PartNode) and row.spec.uid == uid:
                return row
        return None

    def part_assignment(
        self, spec: NodeSpec
    ) -> tuple[Workflow, Step | None, WorkPiece] | None:
        """The workflow/step/part represented by one part row.

        The spec identifies the row, including the step it hangs off.
        A workpiece can appear under several steps, so resolving by uid
        alone would pick whichever row happens to be first.
        """
        if self._doc is None:
            return None
        row = next(
            (
                candidate
                for candidate in self._tree.rows()
                if isinstance(candidate, PartNode)
                and candidate.spec.uid == spec.uid
                and candidate.spec.parent_uid == spec.parent_uid
            ),
            None,
        )
        if row is None:
            return None
        workpiece = self._doc.find_descendant_by_uid(spec.uid)
        if not isinstance(workpiece, WorkPiece):
            return None
        return row.workflow, row.step, workpiece

    # ── Public helpers ────────────────────────────────────────────

    def rows(self):
        """Yields the visible node rows."""
        return self._tree.rows()

    def find_row(self, uid: str):
        """Returns the row with the given uid, or None."""
        return self._tree.find_row(uid)

    def clear_drop_markers(self):
        """Removes workflow and step drop highlights."""
        self._drag.clear_markers()

    def start_rename(self, uid: str) -> bool:
        """Starts inline renaming of the row with the given uid."""
        return self._tree.start_rename(uid)


def _content_kind(item: DocItem | None) -> str | None:
    """The row kind of a document item that is not a step or workflow."""
    if isinstance(item, Group):
        return "group"
    if isinstance(item, WorkPiece):
        return "workpiece"
    return None


def _expansion_key(spec: NodeSpec) -> str:
    """The key expansion state is stored under for a row.

    A section's row uid is namespaced (``section:stock``) so it cannot
    collide with a model uid, but the builder asks about the section by
    name. Both have to use the same key or a toggle would be recorded
    under a name nothing reads.
    """
    if spec.section is not None:
        return spec.section
    return spec.uid
