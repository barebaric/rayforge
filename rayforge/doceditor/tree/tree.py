"""The generic tree container used by the Parts and Operations tabs."""

from gi.repository import Gtk

from ...ui_gtk.shared.gtk import apply_css
from .node import NodeRow

_CSS = """
.rf-tree-list {
    background-color: transparent;
}
"""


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

    Callers rebuild the row list on every model change; rows carry
    their interactions through the callbacks object they were
    constructed with.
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

    def show(self, rows: list[Gtk.Widget], tail: Gtk.Widget | None = None):
        """Replaces the rows and the trailing widget below them.

        The focused row is restored after the rebuild. Otherwise GTK
        moves the focus to the first row and scrolls back to the top,
        losing the user's scroll position on every refresh.
        """
        focus = self._focus_context()

        viewport = self._auto_viewport()
        scroll_to_focus = (
            viewport.get_scroll_to_focus() if viewport is not None else False
        )
        if viewport is not None:
            viewport.set_scroll_to_focus(False)
        try:
            child = self._list.get_first_child()
            while child:
                next_child = child.get_next_sibling()
                self._list.remove(child)
                child = next_child

            for row in rows:
                self._list.append(row)

            child = self._tail_box.get_first_child()
            while child:
                next_child = child.get_next_sibling()
                self._tail_box.remove(child)
                child = next_child
            if tail is not None:
                self._tail_box.append(tail)

            self._restore_focus(focus)
        finally:
            if viewport is not None and scroll_to_focus:
                viewport.set_scroll_to_focus(True)

    def _auto_viewport(self) -> Gtk.Viewport | None:
        """The viewport GTK adds for a non-scrollable child."""
        child = self.get_child()
        return child if isinstance(child, Gtk.Viewport) else None

    def _focus_context(self) -> tuple[str, tuple[int, ...]] | None:
        """The focused row's uid and the child path to the focused widget.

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
        return row.spec.uid, tuple(path)

    def _restore_focus(self, context: tuple[str, tuple[int, ...]] | None):
        """Focuses the matching widget of the rebuilt row."""
        if context is None:
            return
        uid, path = context
        row = self.find_row(uid)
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
        """Returns the row with the given uid, or None."""
        for row in self.rows():
            if row.spec.uid == uid:
                return row
        return None

    def start_rename(self, uid: str) -> bool:
        """Starts inline renaming of the row with the given uid."""
        row = self.find_row(uid)
        if row is None:
            return False
        row.start_rename()
        return True
