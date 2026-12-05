"""The scrolling container that turns row specs into row widgets.

It owns no model and no application state: given a list of
:class:`~rayforge.doceditor.tree.specs.NodeSpec` it keeps the rows whose
identity survived, builds the ones that appeared, and drops the ones
that are gone. That is what preserves focus and scroll position across a
refresh without saving either by hand.
"""

from gi.repository import Gtk

from ...ui_gtk.shared.gtk import apply_css
from .feature_node import FeatureNode
from .group_node import GroupNode
from .node import NodeRow
from .nodes import node_registry
from .placeholder_node import PlaceholderNode
from .section_node import SectionNode
from .setup_node import SetupNode
from .specs import NodeSpec
from .step_node import StepNode
from .stock_node import StockNode
from .target_node import TargetNode
from .workflow_node import WorkflowNode
from .workpiece_node import WorkPieceNode

#: Which widget draws each row kind. The view registers these so the
#: registry, which is GTK-free, never has to name a widget: a kind is
#: declared where its data lives and painted where its widget lives.
_ROW_CLASSES: tuple[tuple[str, type[NodeRow]], ...] = (
    ("section", SectionNode),
    ("placeholder", PlaceholderNode),
    ("feature", FeatureNode),
    ("stock", StockNode),
    ("group", GroupNode),
    ("workpiece", WorkPieceNode),
    ("setup", SetupNode),
    ("workflow", WorkflowNode),
    ("step", StepNode),
    ("target", TargetNode),
)

for _kind, _row_class in _ROW_CLASSES:
    node_registry.register_row(_kind, _row_class)

_CSS = """
.rf-tree-list {
    background-color: transparent;
}
"""


def _row_class_for(kind: str) -> type[NodeRow]:
    """The widget class that paints *kind*.

    A kind with no widget is a declaration someone forgot to paint, so
    the error names both what is missing and what is available rather
    than surfacing later as a KeyError inside a refresh.
    """
    row_class = node_registry.row_class(kind)
    if row_class is None:
        available = ", ".join(sorted(node_registry.kinds())) or "none"
        raise LookupError(
            f"No row class is registered for the {kind!r} row kind. "
            f"Declared kinds: {available}."
        )
    return row_class


def _child_index(widget: Gtk.Widget) -> int:
    """The position of a widget among its siblings."""
    index = 0
    sibling = widget.get_prev_sibling()
    while sibling is not None:
        index += 1
        sibling = sibling.get_prev_sibling()
    return index


def _child_at(widget: Gtk.Widget, index: int) -> Gtk.Widget | None:
    """The nth child of a widget, or None when it has fewer children."""
    child = widget.get_first_child()
    while child is not None and index > 0:
        child = child.get_next_sibling()
        index -= 1
    return child


class TreeWidget(Gtk.ScrolledWindow):
    """Hosts the rows of a tree; stateless beyond its child widgets.

    Callers hand it a fresh list of rows whenever the model changes.
    :meth:`reconcile` keeps rows whose identity survives the change and
    reuses them, so focus, scroll position, selection anchors and any
    controller attached to a row survive an edit that did not remove it.
    """

    def __init__(self):
        super().__init__()
        apply_css(_CSS)
        self.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        self.set_hexpand(True)
        self.set_vexpand(True)

        self._list = Gtk.ListBox()
        self._list.add_css_class("rf-tree-list")
        self._list.set_selection_mode(Gtk.SelectionMode.NONE)

        self._tail_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)

        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        outer.append(self._list)
        outer.append(self._tail_box)
        self.set_child(outer)

    def reconcile(
        self,
        specs: list[NodeSpec],
        host,
        tail: Gtk.Widget | None = None,
    ) -> list[NodeRow]:
        """Makes the displayed rows match *specs*, reusing where possible.

        A row whose ``spec.key`` is still present is kept and refreshed
        with the new spec; only rows whose identity appeared or
        disappeared are created or destroyed. Rows are then moved into
        the given order.

        Unlike a full replacement this keeps the focused widget alive,
        so GTK never has to guess where focus and scroll position should
        go.

        Returns the rows that are newly displayed, which is the set a
        caller has to attach controllers to: a reused row already has
        them.
        """
        focus = self._focus_context()
        viewport = self._auto_viewport()
        scroll_to_focus = (
            viewport.get_scroll_to_focus() if viewport is not None else False
        )
        if viewport is not None:
            viewport.set_scroll_to_focus(False)
        try:
            existing = {row.spec.key: row for row in self.rows()}
            wanted: dict[tuple[str, str, str | None], NodeRow] = {}
            ordered: list[NodeRow] = []
            for spec in specs:
                row_class = _row_class_for(spec.kind)
                current = existing.get(spec.key)
                if current is None or type(current) is not row_class:
                    row = row_class(spec, host)
                else:
                    current.apply_spec(spec)
                    row = current
                ordered.append(row)
                wanted[spec.key] = row

            created = [
                row for row in ordered if row.get_parent() is not self._list
            ]
            for row in existing.values():
                if wanted.get(row.spec.key) is not row:
                    self._list.remove(row)

            # A refresh that only changed labels or classes leaves the
            # order untouched, which is the common case while a slider
            # is being dragged. Only reorder when the sequence changed.
            if [row.spec.key for row in self.rows()] != [
                row.spec.key for row in ordered
            ]:
                for row in list(self.rows()):
                    self._list.remove(row)
                for row in ordered:
                    self._list.append(row)

            self._replace_tail(tail)
            self._restore_focus(focus)
        finally:
            if viewport is not None and scroll_to_focus:
                viewport.set_scroll_to_focus(True)
        return created

    def _auto_viewport(self) -> Gtk.Viewport | None:
        """The viewport GTK adds for a non-scrollable child."""
        child = self.get_child()
        return child if isinstance(child, Gtk.Viewport) else None

    def clear(self):
        """Removes every row."""
        for row in list(self.rows()):
            self._list.remove(row)

    def _replace_tail(self, tail: Gtk.Widget | None) -> None:
        child = self._tail_box.get_first_child()
        while child:
            next_child = child.get_next_sibling()
            self._tail_box.remove(child)
            child = next_child
        if tail is not None:
            self._tail_box.append(tail)

    def _focus_context(
        self,
    ) -> tuple[tuple[str, str, str | None], tuple[int, ...]] | None:
        """The focused row's key and the child path to the focused widget.

        The key, not the uid alone: one part is listed under Parts and
        again under every step that targets it, so a uid names several
        rows and restoring focus by it would pick whichever comes first.

        The path is empty when the row itself holds the focus. Returns
        None when the focus is outside the tree.
        """
        root = self.get_root()
        if not isinstance(root, Gtk.Window):
            return None
        focus = root.get_focus()
        if focus is None:
            return None
        row = focus
        while row is not None and not isinstance(row, NodeRow):
            row = row.get_parent()
        if row is None or row.get_parent() is not self._list:
            return None
        path: list[int] = []
        widget = focus
        while widget is not row:
            parent = widget.get_parent()
            if parent is None:
                return None
            path.append(_child_index(widget))
            widget = parent
        path.reverse()
        return row.spec.key, tuple(path)

    def _restore_focus(
        self,
        context: tuple[tuple[str, str, str | None], tuple[int, ...]] | None,
    ):
        """Focuses the matching widget of the rebuilt row."""
        if context is None:
            return
        key, path = context
        row = self.find_row_by_key(key)
        if row is None:
            return
        target: Gtk.Widget = row
        widget: Gtk.Widget | None = row
        for index in path:
            if widget is None:
                break
            widget = _child_at(widget, index)
        if (
            widget is not None
            and widget.get_focusable()
            and widget.get_visible()
        ):
            target = widget
        target.grab_focus()

    def rows(self):
        """Yields the tree's node rows."""
        child = self._list.get_first_child()
        while child:
            if isinstance(child, NodeRow):
                yield child
            child = child.get_next_sibling()

    def find_row(self, uid: str):
        """Returns the first row with the given uid, or None."""
        for row in self.rows():
            if row.spec.uid == uid:
                return row
        return None

    def find_row_by_key(self, key: tuple[str, str, str | None]):
        """Returns the row with the given identity, or None.

        Use this whenever a row is named across a refresh: a uid alone
        can match several rows.
        """
        for row in self.rows():
            if row.spec.key == key:
                return row
        return None

    def start_rename(self, uid: str) -> bool:
        """Starts inline renaming of the row with the given uid."""
        row = self.find_row(uid)
        if row is None:
            return False
        row.start_rename()
        return True
