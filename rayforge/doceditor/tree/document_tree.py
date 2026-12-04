"""The document tree with setups, stock, parts, and operations."""

from collections.abc import Callable
from gettext import gettext as _
from gettext import ngettext

from blinker import Signal
from gi.repository import Gdk, Gio, Gtk

from ...core.doc import Doc
from ...core.group import Group
from ...core.item import DocItem, VisibleMixin
from ...core.step import Step
from ...core.stock import StockItem
from ...core.workflow import Workflow
from ...core.workpiece import WorkPiece
from .add_workflow_button import WorkflowBar
from .group_node import GroupNode
from .node import CheckMenuItem, NodeRow, show_row_menu
from .part_node import PartNode
from .placeholder_node import PlaceholderNode
from .section_node import SectionNode
from .setup_node import SetupNode
from .specs import NodeSpec
from .step_node import StepNode
from .stock_node import StockNode
from .tree import TreeWidget
from .workflow_node import WorkflowNode
from .workpiece_node import WorkPieceNode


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
        self.workflow_reorder_requested = Signal()
        self.workpiece_assignment_requested = Signal()
        self.stock_settings_requested = Signal()
        self.stock_enabled_toggled = Signal()
        self.active_setup_requested = Signal()
        self.part_delete_requested = Signal()
        self.setup_settings_requested = Signal()
        self.setup_delete_requested = Signal()

        self._doc: Doc | None = None
        self._expanded: set[str] = set()
        self._collapsed_workflows: set[str] = set()
        self._collapsed_steps: set[str] = set()
        self._collapsed_sections: set[str] = set()
        self._selected: set[str] = set()
        self._anchor_row: NodeRow | None = None
        self._tree = TreeWidget()
        self._bar = WorkflowBar()
        self._bar.workflow_requested.connect(self._on_workflow_requested)
        self.append(self._tree)
        self._install_visibility_shortcut()

    # ── Visibility shortcut ───────────────────────────────────────

    def _install_visibility_shortcut(self):
        """Binds Space to toggling the selected workpieces' visibility.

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
        self._selected.clear()
        self._anchor_row = None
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
        self._collapsed_workflows.discard(uid)
        self._collapsed_steps.discard(uid)
        self._expanded.add(uid)
        self.refresh()

    def expand_section(self, name: str):
        """Expands a top-level section and refreshes."""
        if name in self._collapsed_sections:
            self._collapsed_sections.discard(name)
            self.refresh()

    def _section_expanded(self, name: str) -> bool:
        return name not in self._collapsed_sections

    def _expanded_uids(self) -> set[str]:
        expanded = set(self._expanded)
        if self._doc is None:
            return expanded
        for workflow in self._doc.workflows:
            if workflow.uid not in self._collapsed_workflows:
                expanded.add(workflow.uid)
            for step in workflow.steps:
                if step.uid not in self._collapsed_steps:
                    expanded.add(step.uid)
        return expanded

    def on_twisty_toggled(self, spec: NodeSpec):
        if spec.kind == "section":
            name = spec.section
            if name is None:
                return
            if name in self._collapsed_sections:
                self._collapsed_sections.discard(name)
            else:
                self._collapsed_sections.add(name)
        elif spec.kind == "workflow":
            if spec.uid in self._collapsed_workflows:
                self._collapsed_workflows.discard(spec.uid)
            else:
                self._collapsed_workflows.add(spec.uid)
        elif spec.kind == "step":
            if spec.uid in self._collapsed_steps:
                self._collapsed_steps.discard(spec.uid)
            else:
                self._collapsed_steps.add(spec.uid)
                self._expanded.discard(spec.uid)
        elif spec.uid in self._expanded:
            self._expanded.discard(spec.uid)
        else:
            self._expanded.add(spec.uid)
        self.refresh()

    # ── Refresh ───────────────────────────────────────────────────

    def refresh(self):
        if self._doc is None:
            self._tree.show([])
            self._update_visibility_action()
            return
        expanded = self._expanded_uids()
        rows: list[Gtk.Widget] = []
        self._append_stock(rows)
        self._append_parts(rows, expanded)
        self._append_setups(rows)
        self._append_operations(rows, expanded)
        self._tree.show(rows, tail=self._bar)
        self._install_drag_and_drop(rows)
        self.refresh_quick_colors()
        self._update_visibility_action()

    def _update_visibility_action(self):
        """Enables Space only while items with an eye toggle are selected."""
        self._visibility_action.set_enabled(
            bool(self._selected_visibility_items())
        )

    def _append_setups(self, rows: list[Gtk.Widget]):
        doc = self._doc
        assert doc is not None
        expanded = self._section_expanded("setups")
        rows.append(
            SectionNode(
                "setups",
                _("Setups"),
                ngettext("{n} setup", "{n} setups", len(doc.setups)).format(
                    n=len(doc.setups)
                ),
                expanded,
                _("Add setup"),
                self,
            )
        )
        if not expanded:
            return
        if not doc.setups:
            rows.append(PlaceholderNode("setups", _("No setups yet"), self))
            return
        for setup in doc.setups:
            rows.append(
                SetupNode(
                    setup,
                    selected=setup.uid in self._selected,
                    callbacks=self,
                )
            )

    def _append_stock(self, rows: list[Gtk.Widget]):
        doc = self._doc
        assert doc is not None
        expanded = self._section_expanded("stock")
        rows.append(
            SectionNode(
                "stock",
                _("Stock"),
                ngettext(
                    "{n} stock item",
                    "{n} stock items",
                    len(doc.stock_items),
                ).format(n=len(doc.stock_items)),
                expanded,
                _("Add stock"),
                self,
            )
        )
        if not expanded:
            return
        if not doc.stock_items:
            rows.append(PlaceholderNode("stock", _("No stock yet"), self))
            return
        for stock in doc.stock_items:
            rows.append(StockNode(stock, 0, self._selected, self))

    def _append_parts(self, rows: list[Gtk.Widget], expanded: set[str]):
        doc = self._doc
        assert doc is not None
        parts_expanded = self._section_expanded("parts")
        rows.append(
            SectionNode(
                "parts",
                _("Parts"),
                ngettext(
                    "{n} part", "{n} parts", len(doc.all_workpieces)
                ).format(n=len(doc.all_workpieces)),
                parts_expanded,
                _("Import parts"),
                self,
            )
        )
        if not parts_expanded:
            return
        if not doc.content_items:
            rows.append(PlaceholderNode("parts", _("No parts yet"), self))
            return
        for item in doc.content_items:
            if isinstance(item, Group):
                rows.extend(
                    GroupNode.build_rows(
                        item, 0, expanded, self._selected, self
                    )
                )
            elif isinstance(item, WorkPiece):
                rows.extend(
                    WorkPieceNode.build_rows(
                        item, 0, expanded, self._selected, self
                    )
                )

    def _append_operations(self, rows: list[Gtk.Widget], expanded: set[str]):
        doc = self._doc
        assert doc is not None
        operations_expanded = self._section_expanded("operations")
        rows.append(
            SectionNode(
                "operations",
                _("Operations"),
                ngettext(
                    "{n} workflow", "{n} workflows", len(doc.workflows)
                ).format(n=len(doc.workflows)),
                operations_expanded,
                _("Add workflow"),
                self,
            )
        )
        if not operations_expanded:
            return
        if not doc.workflows:
            rows.append(
                PlaceholderNode("operations", _("No workflows yet"), self)
            )
            return
        for workflow in doc.workflows:
            rows.extend(
                WorkflowNode.build_rows(
                    workflow, 0, expanded, self._selected, self
                )
            )

    def _on_workflow_requested(self, bar, color: str):
        self.workflow_requested.send(self, color=color)

    def on_section_add(self, spec: NodeSpec):
        """Reports a section's add button press."""
        if spec.section is not None:
            self.add_requested.send(self, section=spec.section)

    def on_setup_activated(self, spec: NodeSpec):
        """Reports a setup row's active checkbox."""
        setup = self._setup_by_uid(spec.uid)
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
        self._anchor_row = self._row_for_item(items[0]) if items else None
        uids = {item.uid for item in items}
        if uids == self._selected:
            return
        self._selected = uids
        self._apply_selection()

    def _row_for_item(self, item: DocItem) -> NodeRow | None:
        """The row that represents the item, when it can join a range."""
        row = self.find_row(item.uid)
        if row is None or not self._is_multi_selectable(row.spec):
            return None
        return row

    @staticmethod
    def _is_multi_selectable(spec: NodeSpec) -> bool:
        return spec.multi_selectable

    def _apply_selection(self):
        for row in self._tree.rows():
            row.set_selected(row.spec.uid in self._selected)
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
        if spec.kind != "group" or self._doc is None:
            return
        group = self._doc.find_descendant_by_uid(spec.uid)
        self.group_hovered.send(
            self, group=group if hovered and isinstance(group, Group) else None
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
            if uid not in self._selected or uid in seen:
                continue
            seen.add(uid)
            if clicked is not None and clicked.uid == uid:
                specs.append(clicked)
            else:
                specs.append(row.spec)
        return specs

    def _uids_in_range(
        self, anchor: NodeRow, target: NodeRow
    ) -> set[str] | None:
        """The selectable canvas items between two visible rows."""
        rows = list(self._tree.rows())
        try:
            start = rows.index(anchor)
            end = rows.index(target)
        except ValueError:
            return None
        if start > end:
            start, end = end, start
        return {
            row.spec.uid
            for row in rows[start : end + 1]
            if self._is_multi_selectable(row.spec)
        }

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
        row = row if row is not None else self.find_row(spec.uid)
        multi = self._is_multi_selectable(spec)
        if (
            extend
            and multi
            and self._anchor_row is not None
            and row is not None
        ):
            range_uids = self._uids_in_range(self._anchor_row, row)
            if range_uids is not None:
                if toggle:
                    self._selected |= range_uids
                else:
                    self._selected = range_uids
            else:
                self._selected = {spec.uid}
                self._anchor_row = row
        else:
            if toggle and multi:
                if spec.uid in self._selected:
                    self._selected.discard(spec.uid)
                else:
                    self._selected.add(spec.uid)
            else:
                self._selected = {spec.uid}
            self._anchor_row = row if multi else None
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
            setup = self._setup_by_uid(spec.uid)
            if setup is not None:
                self.setup_settings_requested.send(self, setup=setup)
        elif spec.kind == "workflow":
            workflow = self._workflow_by_uid(spec.uid)
            if workflow is not None:
                self.workflow_settings_requested.send(self, workflow=workflow)
        elif spec.kind == "step":
            step = self._step_by_uid(spec.uid)
            if step is not None:
                self.step_settings_requested.send(self, step=step)
        elif spec.kind == "stock" and self._doc is not None:
            stock = self._doc.find_descendant_by_uid(spec.uid)
            if isinstance(stock, StockItem):
                self.stock_settings_requested.send(self, stock=stock)

    def on_row_renamed(self, spec: NodeSpec, name: str):
        self.rename_requested.send(self, uid=spec.uid, name=name)

    def on_eye_toggled(self, spec: NodeSpec):
        if spec.kind == "workflow":
            workflow = self._workflow_by_uid(spec.uid)
            if workflow is not None:
                self.visibility_toggled.send(
                    self, item=workflow, on=not spec.on
                )
            return
        if self._doc is None:
            return
        item = self._doc.find_descendant_by_uid(spec.uid)
        if item is not None:
            self.visibility_toggled.send(self, item=item, on=not spec.on)

    # ── Context menus ─────────────────────────────────────────────

    def on_row_context_menu(
        self, spec: NodeSpec, row: NodeRow, x: float, y: float
    ):

        if spec.kind == "setup":
            self._show_setup_menu(spec, row, x, y)
        elif spec.kind == "workflow":
            self._show_workflow_menu(spec, row, x, y)
        elif isinstance(row, StepNode):
            show_row_menu(row, self._step_menu_items(row.step), x=x, y=y)
        elif isinstance(row, PartNode):
            self._show_part_menu(spec, row, x, y)
        elif isinstance(row, StockNode):
            stock = (
                self._doc.find_descendant_by_uid(spec.uid)
                if self._doc is not None
                else None
            )
            if isinstance(stock, StockItem):
                show_row_menu(row, self._stock_menu_items(stock), x=x, y=y)
        else:
            show_row_menu(
                row,
                [(_("Rename"), lambda: self.start_rename(spec.uid))],
                x=x,
                y=y,
            )

    def _show_setup_menu(
        self, spec: NodeSpec, row: NodeRow, x: float, y: float
    ):
        setup = self._setup_by_uid(spec.uid)
        if setup is None:
            return
        items: list[tuple[str, Callable[[], object]] | CheckMenuItem] = [
            CheckMenuItem(
                _("Active Setup"),
                lambda: self.active_setup_requested.send(self, setup=setup),
                self._doc is not None
                and self._doc.active_setup_uid == setup.uid,
            ),
            (
                _("Setup Settings…"),
                lambda: self.setup_settings_requested.send(self, setup=setup),
            ),
            (
                _("Rename"),
                lambda: self.start_rename(setup.uid),
            ),
        ]
        if not setup.workflows:
            items.append(
                (
                    _("Delete"),
                    lambda: self.setup_delete_requested.send(
                        self, setup=setup
                    ),
                )
            )
        show_row_menu(row, items, x=x, y=y)

    def _stock_menu_items(
        self, stock: StockItem
    ) -> list[tuple[str, Callable[[], object]]]:
        return [
            (
                _("Stock Settings…"),
                lambda: self.stock_settings_requested.send(self, stock=stock),
            ),
            (
                _("Disable Stock") if stock.enabled else _("Enable Stock"),
                lambda: self.stock_enabled_toggled.send(
                    self, stock=stock, enabled=not stock.enabled
                ),
            ),
            (
                _("Rename"),
                lambda: self.start_rename(stock.uid),
            ),
        ]

    def _show_workflow_menu(
        self, spec: NodeSpec, row: NodeRow, x: float, y: float
    ):
        workflow = self._workflow_by_uid(spec.uid)
        if workflow is None:
            return
        show_row_menu(row, self._workflow_menu_items(workflow), x=x, y=y)

    def _workflow_menu_items(
        self, workflow: Workflow
    ) -> list[tuple[str, Callable[[], object]]]:
        return [
            (
                _("Workflow Settings…"),
                lambda: self.workflow_settings_requested.send(
                    self, workflow=workflow
                ),
            ),
            (
                _("Disable Workflow")
                if workflow.enabled
                else _("Enable Workflow"),
                lambda: self.workflow_enabled_toggled.send(
                    self, workflow=workflow, enabled=not workflow.enabled
                ),
            ),
            (
                _("Rename"),
                lambda: self.start_rename(workflow.uid),
            ),
            (
                _("Delete"),
                lambda: self.workflow_delete_requested.send(
                    self, workflow=workflow
                ),
            ),
        ]

    def _step_menu_items(
        self, step: Step
    ) -> list[tuple[str, Callable[[], object]]]:
        return [
            (
                _("Disable Step") if step.enabled else _("Enable Step"),
                lambda: self.step_enabled_toggled.send(
                    self, step=step, enabled=not step.enabled
                ),
            ),
            (
                _("Step Settings…"),
                lambda: self.step_settings_requested.send(self, step=step),
            ),
            (
                _("Rename"),
                lambda: self.start_rename(step.uid),
            ),
            (
                _("Delete"),
                lambda: self.step_delete_requested.send(self, step=step),
            ),
        ]

    def _show_part_menu(
        self, spec: NodeSpec, row: PartNode, x: float, y: float
    ):
        items: list[tuple[str, Callable[[], object]]] = [
            (_("Rename"), lambda: self.start_rename(spec.uid)),
        ]
        if row.step is not None:
            uids = [uid for uid in row.step.workpiece_uids if uid != spec.uid]
            items.append(
                (
                    _("Remove from Step"),
                    lambda: self.step_parts_changed.send(
                        self, step=row.step, workpiece_uids=uids
                    ),
                )
            )
        workpiece = (
            self._doc.find_descendant_by_uid(spec.uid)
            if self._doc is not None
            else None
        )
        if isinstance(workpiece, WorkPiece):
            items.append(
                (
                    _("Delete"),
                    lambda: self.part_delete_requested.send(
                        self, workpiece=workpiece
                    ),
                )
            )
        show_row_menu(row, items, x=x, y=y)

    # ── Model lookups ─────────────────────────────────────────────

    def _setup_by_uid(self, uid: str):
        if self._doc is None:
            return None
        for setup in self._doc.setups:
            if setup.uid == uid:
                return setup
        return None

    def _workflow_by_uid(self, uid: str):
        if self._doc is None:
            return None
        for workflow in self._doc.workflows:
            if workflow.uid == uid:
                return workflow
        return None

    def _step_by_uid(self, uid: str):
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

    # ── Drag and drop ─────────────────────────────────────────────

    def _install_drag_and_drop(self, rows):

        for row in rows:
            if isinstance(row, WorkPieceNode):
                self._make_workpiece_draggable(row)
            elif isinstance(row, WorkflowNode):
                self._make_workflow_draggable(row)
                self._add_workpiece_drop_target(
                    row, self._on_workpiece_workflow_drop
                )
            elif isinstance(row, StepNode):
                self._add_workpiece_drop_target(
                    row, self._on_workpiece_step_drop
                )
            elif isinstance(row, PartNode):
                self._make_part_draggable(row)

    def _make_workpiece_draggable(self, row):
        source = Gtk.DragSource(actions=Gdk.DragAction.COPY)
        source.connect("prepare", self._on_drag_prepare, row)
        source.connect("drag-end", self._on_drag_end)
        row.add_controller(source)

    def _make_workflow_draggable(self, row: WorkflowNode):
        source = Gtk.DragSource(actions=Gdk.DragAction.MOVE)
        source.connect("prepare", self._on_drag_prepare, row)
        source.connect("drag-end", self._on_drag_end)
        row.add_controller(source)

        target = Gtk.DropTarget.new(WorkflowNode, Gdk.DragAction.MOVE)
        target.connect("motion", self._on_workflow_motion, row)
        target.connect("leave", self._on_drag_leave, row)
        target.connect("drop", self._on_workflow_drop, row)
        row.add_controller(target)

    def _make_part_draggable(self, row):

        source = Gtk.DragSource(actions=Gdk.DragAction.MOVE)
        source.connect("prepare", self._on_drag_prepare, row)
        source.connect("drag-end", self._on_drag_end)
        row.add_controller(source)

        target = Gtk.DropTarget.new(PartNode, Gdk.DragAction.MOVE)
        target.connect("motion", self._on_part_motion, row)
        target.connect("leave", self._on_drag_leave, row)
        target.connect("drop", self._on_part_drop, row)
        row.add_controller(target)

    def _add_workpiece_drop_target(self, row, drop_handler):
        target = Gtk.DropTarget.new(WorkPieceNode, Gdk.DragAction.COPY)
        target.connect("motion", self._on_workpiece_motion, row)
        target.connect("leave", self._on_drag_leave, row)
        target.connect("drop", drop_handler, row)
        row.add_controller(target)

    def _on_drag_prepare(self, source, x, y, row):
        return Gdk.ContentProvider.new_for_value(row)

    def _on_drag_end(self, source, drag, delete_data):
        self._clear_drop_markers()

    def clear_drop_markers(self):
        """Removes workflow and step drop highlights."""
        self._clear_drop_markers()

    def _clear_drop_markers(self):
        for row in self._tree.rows():
            row.remove_css_class("drop-above")
            row.remove_css_class("drop-below")
            row.remove_css_class("drop-into")

    def _mark_drop(self, row, above: bool):
        self._clear_drop_markers()
        row.add_css_class("drop-above" if above else "drop-below")

    def _mark_drop_into(self, row):
        self._clear_drop_markers()
        row.add_css_class("drop-into")

    def _on_drag_leave(self, target, row):
        self._clear_drop_markers()

    def _autoscroll(self, row, y):
        """Scrolls the tree while a drag approaches its top or bottom."""
        _x, tree_y = row.translate_coordinates(self._tree, 0, y)
        adjustment = self._tree.get_vadjustment()
        if adjustment is None:
            return
        height = self._tree.get_height()
        margin = 28
        step = 12
        value = adjustment.get_value()
        lower = adjustment.get_lower()
        upper = adjustment.get_upper() - adjustment.get_page_size()
        if tree_y < margin:
            adjustment.set_value(max(lower, value - step))
        elif tree_y > height - margin:
            adjustment.set_value(min(upper, value + step))

    def _on_workflow_motion(self, target, x, y, row):
        self._mark_drop(row, y < row.get_height() / 2)
        self._autoscroll(row, y)
        return Gdk.DragAction.MOVE

    def _on_part_motion(self, target, x, y, row):
        self._mark_drop(row, y < row.get_height() / 2)
        self._autoscroll(row, y)
        return Gdk.DragAction.MOVE

    def _on_workpiece_motion(self, target, x, y, row):
        self._mark_drop_into(row)
        self._autoscroll(row, y)
        return Gdk.DragAction.COPY

    def _on_workflow_drop(self, target, value, x, y, row):
        self._clear_drop_markers()
        if self._doc is None or not isinstance(value, WorkflowNode):
            return False
        source_workflow = self._workflow_by_uid(value.spec.uid)
        target_workflow = self._workflow_by_uid(row.spec.uid)
        if source_workflow is None or target_workflow is None:
            return False
        order = list(self._doc.workflows)
        if source_workflow not in order:
            return False
        order.remove(source_workflow)
        target_index = order.index(target_workflow)
        if y >= row.get_height() / 2:
            target_index += 1
        order.insert(target_index, source_workflow)
        self.workflow_reorder_requested.send(self, workflows=order)
        return True

    def _on_part_drop(self, target, value, x, y, row):

        self._clear_drop_markers()
        if not isinstance(value, PartNode) or not isinstance(row, PartNode):
            return False
        step = row.step
        if step is None or value.step is not step:
            return False
        uids = list(step.workpiece_uids)
        source_uid = value.spec.uid
        target_uid = row.spec.uid
        if source_uid == target_uid or source_uid not in uids:
            return False
        uids.remove(source_uid)
        target_index = uids.index(target_uid)
        if y >= row.get_height() / 2:
            target_index += 1
        uids.insert(target_index, source_uid)
        self.step_parts_changed.send(self, step=step, workpiece_uids=uids)
        return True

    def _on_workpiece_workflow_drop(self, target, value, x, y, row):
        self._clear_drop_markers()
        if not isinstance(value, WorkPieceNode):
            return False
        workflow = self._workflow_by_uid(row.spec.uid)
        if workflow is None:
            return False
        return self._request_workpiece_assignment(value.workpiece, workflow)

    def _on_workpiece_step_drop(self, target, value, x, y, row):
        self._clear_drop_markers()
        if not isinstance(value, WorkPieceNode):
            return False
        step = self._step_by_uid(row.spec.uid)
        if step is None:
            return False
        return self._request_workpiece_assignment(
            value.workpiece, step.workflow, step
        )

    def _request_workpiece_assignment(
        self, workpiece, workflow, step=None
    ) -> bool:
        if workflow is None:
            return False
        if step is not None and (
            step.workflow is not workflow or not step.needs_workpieces
        ):
            return False
        targets = [step] if step is not None else workflow.steps
        if not any(
            target.needs_workpieces
            and workpiece.uid not in target.workpiece_uids
            for target in targets
        ):
            return False
        self.workpiece_assignment_requested.send(
            self,
            workflow=workflow,
            step=step,
            workpiece_uid=workpiece.uid,
        )
        return True

    # ── Public helpers ────────────────────────────────────────────

    def rows(self):
        """Yields the visible node rows."""
        return self._tree.rows()

    def find_row(self, uid: str):
        """Returns the row with the given uid, or None."""
        return self._tree.find_row(uid)

    def start_rename(self, uid: str) -> bool:
        """Starts inline renaming of the row with the given uid."""
        return self._tree.start_rename(uid)
