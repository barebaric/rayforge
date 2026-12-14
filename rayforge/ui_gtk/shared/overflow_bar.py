"""A horizontal container that moves items that do not fit into a menu."""

from collections.abc import Callable
from dataclasses import dataclass
from gettext import gettext as _

from gi.repository import Graphene, Gsk, Gtk

from ..icons import get_icon


@dataclass(eq=False)
class OverflowItem:
    """One widget managed by :class:`OverflowBar`."""

    widget: Gtk.Widget
    priority: int = 0
    label: str | None = None
    icon_name: str | None = None
    action_name: str | None = None
    callback: Callable[[], None] | None = None
    is_separator: bool = False
    label_source: Gtk.Widget | None = None
    row: Gtk.ListBoxRow | None = None
    row_label: Gtk.Label | None = None
    row_button: Gtk.Button | None = None


class OverflowBar(Gtk.Widget):
    """Lays out widgets in a row and folds overflowing ones into a menu.

    Items with a higher *priority* stay visible longer when space is
    tight. Separators are dropped before any interactive item and never
    appear in the overflow menu.
    """

    _SEPARATOR_PRIORITY = -1000

    def __init__(self, spacing: int = 6, **kwargs):
        super().__init__(**kwargs)
        self._spacing = spacing
        self._items: list[OverflowItem] = []
        self._overflowed: list[OverflowItem] = []
        self.set_hexpand(True)

        self.overflow_popover = Gtk.Popover()
        self.overflow_popover.set_has_arrow(True)
        self.overflow_popover.connect("show", self._on_overflow_show)

        self._overflow_list = Gtk.ListBox()
        self._overflow_list.set_selection_mode(Gtk.SelectionMode.NONE)
        self._overflow_list.add_css_class("popover-list")
        self.overflow_popover.set_child(self._overflow_list)

        self.overflow_button = Gtk.MenuButton(
            child=get_icon("open-menu-symbolic"),
            popover=self.overflow_popover,
            tooltip_text=_("More toolbar actions"),
        )
        self.overflow_button.set_visible(False)
        self.overflow_button.set_parent(self)
        self.overflow_menu = self.overflow_popover

    def append(
        self,
        child: Gtk.Widget,
        *,
        priority: int = 0,
        label: str | None = None,
        icon_name: str | None = None,
        action_name: str | None = None,
        callback: Callable[[], None] | None = None,
        is_separator: bool = False,
        label_source: Gtk.Widget | None = None,
    ):
        child.set_parent(self)
        if is_separator:
            priority = self._SEPARATOR_PRIORITY
        item = OverflowItem(
            widget=child,
            priority=priority,
            label=label,
            icon_name=icon_name,
            action_name=action_name,
            callback=callback,
            is_separator=is_separator,
            label_source=label_source,
        )
        if not is_separator and (
            label is not None
            or icon_name is not None
            or action_name is not None
            or callback is not None
            or label_source is not None
        ):
            self._create_row(item)
        self._items.append(item)
        self.queue_resize()

    def _create_row(self, item: OverflowItem):
        row = Gtk.ListBoxRow()
        button = Gtk.Button()
        button.set_has_frame(False)
        content = Gtk.Box(spacing=6)
        if item.icon_name:
            content.append(get_icon(item.icon_name))
        row_label = Gtk.Label()
        row_label.set_halign(Gtk.Align.START)
        content.append(row_label)
        button.set_child(content)
        if item.action_name:
            button.set_action_name(item.action_name)
        if item.callback:
            button.connect(
                "clicked",
                lambda _button, callback=item.callback: callback(),
            )
        button.connect("clicked", self._on_row_clicked)
        row.set_child(button)
        row.set_visible(False)
        self._overflow_list.append(row)
        item.row = row
        item.row_label = row_label
        item.row_button = button
        self._sync_row_label(item)

    def _on_row_clicked(self, _button):
        self.overflow_popover.popdown()

    def _on_overflow_show(self, _popover):
        for item in self._overflowed:
            self._sync_row_label(item)

    def _sync_row_label(self, item: OverflowItem):
        if item.row_label is None:
            return
        if item.label is not None:
            text = item.label
        else:
            source = item.label_source or item.widget
            if isinstance(source, Gtk.Label):
                text = source.get_text()
            else:
                text = source.get_tooltip_text() or ""
        item.row_label.set_label(text)

    def _visible_items(self) -> list[OverflowItem]:
        return [item for item in self._items if item.widget.get_visible()]

    @property
    def overflowed_widgets(self) -> list[Gtk.Widget]:
        return [item.widget for item in self._overflowed]

    def is_overflowed(self, widget: Gtk.Widget) -> bool:
        return any(item.widget is widget for item in self._overflowed)

    def do_get_request_mode(self):
        return Gtk.SizeRequestMode.CONSTANT_SIZE

    def do_measure(self, orientation, for_size):
        items = self._visible_items()
        if orientation == Gtk.Orientation.VERTICAL:
            minimum = 0
            natural = 0
            for item in items:
                child_min, child_nat, _, _ = item.widget.measure(
                    orientation, -1
                )
                minimum = max(minimum, child_min)
                natural = max(natural, child_nat)
            ov_min, ov_nat, _, _ = self.overflow_button.measure(
                orientation, -1
            )
            minimum = max(minimum, ov_min)
            natural = max(natural, ov_nat)
            return (minimum, natural, -1, -1)

        total_nat = 0
        for item in items:
            _, child_nat, _, _ = item.widget.measure(orientation, -1)
            total_nat += child_nat
        if items:
            total_nat += (len(items) - 1) * self._spacing
            ov_min, _, _, _ = self.overflow_button.measure(orientation, -1)
            return (ov_min, total_nat, -1, -1)
        return (0, 0, -1, -1)

    def do_size_allocate(self, width, height, baseline):
        items = self._visible_items()
        widths = {}
        for item in items:
            _, width_nat, _, _ = item.widget.measure(
                Gtk.Orientation.HORIZONTAL, height
            )
            widths[id(item)] = width_nat

        total_width = sum(widths.values())
        if items:
            total_width += (len(items) - 1) * self._spacing

        selected = list(items)
        if total_width > width:
            ov_width, _, _, _ = self.overflow_button.measure(
                Gtk.Orientation.HORIZONTAL, height
            )
            while selected:
                span = sum(widths[id(item)] for item in selected)
                if len(selected) > 1:
                    span += (len(selected) - 1) * self._spacing
                if span + self._spacing + ov_width <= width:
                    break
                drop_index = min(
                    range(len(selected)),
                    key=lambda index: (
                        selected[index].priority,
                        -index,
                    ),
                )
                selected.pop(drop_index)

        selected_set = set(id(item) for item in selected)
        overflow_items = [
            item
            for item in items
            if id(item) not in selected_set and not item.is_separator
        ]
        self._set_overflowed(overflow_items)

        x = 0
        for item in items:
            child = item.widget
            if id(item) in selected_set:
                child.set_child_visible(True)
                child_width = widths[id(item)]
                transform = Gsk.Transform().translate(
                    Graphene.Point().init(x, 0)
                )
                child.allocate(
                    child_width, height, baseline, transform
                )
                x += child_width + self._spacing
            else:
                child.set_child_visible(False)

        if overflow_items:
            self.overflow_button.set_visible(True)
            ov_width, _, _, _ = self.overflow_button.measure(
                Gtk.Orientation.HORIZONTAL, height
            )
            transform = Gsk.Transform().translate(
                Graphene.Point().init(x, 0)
            )
            self.overflow_button.allocate(
                ov_width, height, baseline, transform
            )
        else:
            self.overflow_button.set_visible(False)

    def _set_overflowed(self, items: list[OverflowItem]):
        if [id(item) for item in items] == [
            id(item) for item in self._overflowed
        ]:
            return
        self._overflowed = list(items)
        overflow_set = set(id(item) for item in self._overflowed)
        for item in self._items:
            if item.row is not None:
                item.row.set_visible(id(item) in overflow_set)
        for item in self._overflowed:
            self._sync_row_label(item)
