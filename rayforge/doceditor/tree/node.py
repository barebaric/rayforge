"""The base row widget shared by all tree node types."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from gettext import gettext as _
from typing import TYPE_CHECKING

from gi.repository import Gdk, Gio, GLib, Gtk, Pango

from ...ui_gtk.icons import get_icon
from ...ui_gtk.shared.gtk import apply_css
from ...ui_gtk.shared.gtk_color import accent_color_class
from .nodes import node_registry
from .specs import NodeSpec

if TYPE_CHECKING:
    from .document_tree import DocumentTree
    from .drag_drop import DragController

# Row layout. The indent and the trailing gap line the eye toggles of
# rows at different depths up with one another.
_DEPTH_INDENT = 16
_ROW_MARGIN_START = 6
_ROW_MARGIN_END = 6
#: Width of the trailing border that carries a row's color.
_COLOR_BORDER_WIDTH = 4

#: CSS classes generated per color, keyed by the hex value. The palette
#: is user data, so the colors cannot be enumerated in the static sheet.
_COLOR_CLASSES: dict[str, str] = {}


_CSS = """
.rf-tree-list > row {
    background-color: transparent;
    border-radius: 6px;
    margin: 0 4px;
    padding: 0;
    border: none;
}
.rf-tree-list > row .rf-row {
    padding: 1px 4px;
    border-radius: 6px;
}
.rf-tree-list > row:hover .rf-row {
    background-color: alpha(currentColor, 0.06);
}
.rf-tree-list > row.selected-row .rf-row {
    background-color: alpha(@accent_bg_color, 0.25);
}
.rf-tree-list > row.rf-workflow-row .rf-row {
    padding: 3px 4px;
}
.rf-tree-list > row.rf-setup .rf-row {
    padding: 4px 4px;
}
.rf-tree-list > row.rf-colored {
    margin-right: 0;
    border-top-right-radius: 0;
    border-bottom-right-radius: 0;
}
.rf-tree-list > row.rf-colored:hover {
    background-color: alpha(currentColor, 0.06);
}
.rf-tree-list > row.rf-colored:hover .rf-row {
    background-color: transparent;
}
.rf-tree-list > row.rf-colored.selected-row {
    background-color: alpha(@accent_bg_color, 0.25);
}
.rf-tree-list > row.rf-colored.selected-row .rf-row {
    background-color: transparent;
}
.rf-tree-list > row.rf-colored .rf-row {
    border-top-right-radius: 0;
    border-bottom-right-radius: 0;
}
.rf-tree-list > row.off .rf-name,
.rf-tree-list > row.off .rf-detail,
.rf-tree-list > row.off .rf-icon {
    opacity: 0.45;
}
.rf-detail {
    font-size: 93%;
    opacity: 0.6;
}
.rf-subtitle {
    font-size: 90%;
    opacity: 0.6;
}
.rf-tree-list > row.rf-workflow-disabled .rf-name {
    text-decoration: line-through;
}
.rf-tree-list > row.rf-feature .rf-row {
    padding-top: 3px;
    padding-bottom: 3px;
    min-height: 0;
}
.rf-tree-list > row.rf-feature {
    min-height: 0;
}
.rf-tree-list > row.rf-feature .rf-name,
.rf-tree-list > row.rf-feature .rf-detail {
    font-size: 90%;
    opacity: 0.6;
}
.rf-tree-list > row.rf-section {
    margin: 8px 4px 2px 4px;
    min-height: 0;
}
.rf-section-header {
    background-color: alpha(currentColor, 0.07);
    border: 1px solid alpha(currentColor, 0.1);
    border-radius: 11px;
    padding: 3px 13px;
    min-height: 38px;
}
.rf-section-title {
    font-size: 105%;
    font-weight: 600;
}
.rf-section-subtitle {
    font-size: 90%;
    opacity: 0.6;
}
.rf-tree-list > row.rf-placeholder {
    min-height: 0;
}
.rf-placeholder-label {
    padding: 3px 8px;
    font-size: 90%;
    font-style: italic;
    opacity: 0.5;
}
/* A drop edge is one straight line and nothing else. It is drawn on the
   row's content box rather than across the whole row, because that box
   starts at the row's indent: a line for a drop among a group's children
   then begins further in than one for a drop beside the group, which is
   what tells the two apart. The box's 6px radius would bend the line at
   the ends, so the radius is cleared, and its background is cleared too:
   a line drawn over a filled box is hard to see, and the line is the
   whole message. Both background-color and background-image are cleared
   because a theme may paint a hover or selection with either. */
.rf-tree-list > row.drop-above,
.rf-tree-list > row.drop-below {
    background-color: transparent;
    background-image: none;
}
.rf-tree-list > row.drop-above .rf-row,
.rf-tree-list > row.drop-below .rf-row {
    border-radius: 0;
    background-color: transparent;
    background-image: none;
}
.rf-tree-list > row.drop-above .rf-row {
    box-shadow: inset 0 3px 0 @accent_bg_color;
}
.rf-tree-list > row.drop-below .rf-row {
    box-shadow: inset 0 -3px 0 @accent_bg_color;
}
/* A drop into a row fills the row's content box and only that: painting
   the row as well would draw two overlapping tints. */
.rf-tree-list > row.drop-into {
    background-color: transparent;
    background-image: none;
}
.rf-tree-list > row.drop-into .rf-row {
    background-color: alpha(@accent_bg_color, 0.3);
}
.rf-pill {
    background-color: alpha(currentColor, 0.08);
    border-radius: 99px;
    padding: 8px 16px;
}
.rf-pill-title {
    font-weight: 700;
}
.rf-pill-swatch {
    padding: 0;
    min-width: 22px;
    min-height: 22px;
    border-radius: 8px;
}
.rf-swatch {
    min-width: 22px;
    min-height: 22px;
    border-radius: 6px;
    padding: 0;
}
.rf-swatch.taken {
    box-shadow: 0 0 0 2px @accent_bg_color;
}
"""


def _replace_icon(button: Gtk.Button, icon_name: str, size: int) -> None:
    """Swaps a button's child for a freshly built icon.

    ``get_icon`` returns a ready-made image rather than a name, so an
    icon that changes with the row's state is replaced instead of
    mutated. Rebuilding is cheap because the loader caches the file.
    """
    button.set_child(get_icon(icon_name))
    child = button.get_child()
    if isinstance(child, Gtk.Image):
        child.set_pixel_size(size)


def _hex_to_rgb(color: str) -> tuple[float, float, float]:
    value = color.lstrip("#")
    return (
        int(value[0:2], 16) / 255,
        int(value[2:4], 16) / 255,
        int(value[4:6], 16) / 255,
    )


def _draw_rect(area, ctx, width, height, color: str):
    radius = min(width, height) * 0.25
    ctx.set_source_rgb(*_hex_to_rgb(color))
    ctx.new_sub_path()
    ctx.arc(width - radius, radius, radius, -90 * 3.1416 / 180, 0)
    ctx.arc(width - radius, height - radius, radius, 0, 90 * 3.1416 / 180)
    ctx.arc(
        radius,
        height - radius,
        radius,
        90 * 3.1416 / 180,
        180 * 3.1416 / 180,
    )
    ctx.arc(radius, radius, radius, 180 * 3.1416 / 180, 270 * 3.1416 / 180)
    ctx.close_path()
    ctx.fill()


def color_border_class(color: str) -> str:
    """A CSS class drawing a trailing border in the given hex color.

    Classes are generated once per color because the palette is user
    data rather than something the static stylesheet can enumerate. The
    name derives from the hex value instead of :func:`hash`, which is
    salted per process, so the same color keeps its class between runs.
    """
    cached = _COLOR_CLASSES.get(color)
    if cached is not None:
        return cached
    suffix = color.lstrip("#").lower()
    class_name = f"rf-color-{suffix}"
    _COLOR_CLASSES[color] = class_name
    apply_css(
        f".rf-tree-list > row.{class_name} {{"
        f" border-right: {_COLOR_BORDER_WIDTH}px solid {color}; }}"
    )
    return class_name


def swatch_button(color: str, diameter: int = 22) -> Gtk.Button:
    """Returns a flat button filled edge to edge with the hex color."""
    button = Gtk.Button(css_classes=["rf-swatch"])
    area = Gtk.DrawingArea()
    area.set_size_request(diameter, diameter)
    area.set_draw_func(_draw_rect, color)
    button.set_child(area)
    return button


@dataclass(frozen=True)
class CheckMenuItem:
    """A checkable entry in a row context menu."""

    label: str
    callback: Callable[[], object]
    checked: bool


def lock_and_pin_menu_items(
    host: "DocumentTree", item
) -> list[CheckMenuItem]:
    """Context-menu entries for an item's lock and keep-on-top state."""
    return [
        CheckMenuItem(
            _("Lock"),
            lambda: host.locked_toggled.send(
                host, item=item, locked=not item.locked
            ),
            item.locked,
        ),
        CheckMenuItem(
            _("Keep on Top"),
            lambda: host.keep_on_top_toggled.send(
                host, item=item, on=not item.keep_on_top
            ),
            item.keep_on_top,
        ),
    ]


def show_row_menu(
    row: Gtk.Widget,
    items: Sequence[tuple[str, Callable[[], object]] | CheckMenuItem],
    x: float = 0,
    y: float = 0,
):
    """Shows a native context menu at the click point inside *row*.

    ``items`` are (label, callback) pairs or checkable menu entries.
    """
    menu = Gio.Menu()
    actions = Gio.SimpleActionGroup()

    def add_action(name: str, callback, checked: bool | None = None) -> None:
        if checked is None:
            action = Gio.SimpleAction.new(name, None)
        else:
            action = Gio.SimpleAction.new_stateful(
                name, None, GLib.Variant.new_boolean(checked)
            )

        def activate(_action, _parameter):
            popover.popdown()

            def invoke():
                callback()
                return GLib.SOURCE_REMOVE

            GLib.idle_add(invoke)

        action.connect("activate", activate)
        actions.add_action(action)

    for index, item in enumerate(items):
        name = f"item-{index}"
        if isinstance(item, CheckMenuItem):
            add_action(name, item.callback, item.checked)
            menu.append_item(Gio.MenuItem.new(item.label, f"row.{name}"))
        else:
            label, callback = item
            add_action(name, callback)
            menu.append_item(Gio.MenuItem.new(label, f"row.{name}"))

    popover = Gtk.PopoverMenu.new_from_model(menu)
    popover.set_parent(row)
    popover.set_has_arrow(False)
    point = Gdk.Rectangle()
    point.x = int(x)
    point.y = int(y)
    point.width = 1
    point.height = 1
    popover.set_pointing_to(point)
    popover.insert_action_group("row", actions)
    popover.connect("closed", lambda p: p.unparent())
    popover.popup()
    return popover


class NodeRow(Gtk.ListBoxRow):
    """Base class for the widget that draws one :class:`NodeSpec`.

    The row renders the spec it is given and reports gestures back to
    the tree (``host``). It holds no model object: when a menu or a drop
    handler needs the document item, it asks the host by uid. That keeps
    one source of truth for the model and stops rows from going stale
    between refreshes.

    A subclass states what it looks like (``has_twisty``, ``has_eye``,
    ``css_class``, the margins) and what it does (``menu_items``,
    ``on_activate``). The base assembles the widgets.
    """

    #: Whether the row shows an expander, an eye, an active checkbox.
    has_twisty = True
    has_eye = True
    has_active_toggle = False
    #: Extra CSS class for this row kind.
    css_class: str | None = None
    #: Extra start margin, beyond the depth indent.
    lead_width = 0
    #: Extra end margin, to clear a column this row does not draw.
    trail_width = 0
    #: Whether the row reports hover, so the canvas can outline it.
    hover_reporting = False

    def __init__(self, spec: NodeSpec, host: "DocumentTree"):
        super().__init__()
        apply_css(_CSS)
        self.spec = spec
        self._host = host
        self._name_label: Gtk.Label | None = None
        self._subtitle_label: Gtk.Label | None = None
        self._detail_label: Gtk.Label | None = None
        self._eye_button: Gtk.Button | None = None
        self._lock_button: Gtk.Button | None = None
        self._pin_button: Gtk.Button | None = None
        self._active_button: Gtk.ToggleButton | None = None
        self._updating_active = False
        self._twisty: Gtk.Button | None = None
        self._lead: Gtk.Widget | None = None
        self._row_box: Gtk.Box | None = None
        self._title_label: Gtk.Label | None = None
        self._placeholder_label: Gtk.Label | None = None
        self._chevron_image: Gtk.Image | None = None
        self._renaming = False
        # A section header colors its chevron once it is on screen. One
        # handler for the row's whole life: connecting per build would
        # stack a handler on every refresh and keep the discarded icon
        # of each one alive.
        self.connect("map", self._apply_section_accent)
        self._build(spec)

    # ── What a subclass answers ───────────────────────────────────

    def menu_items(
        self,
    ) -> Sequence[tuple[str, Callable[[], object]] | CheckMenuItem]:
        """Context-menu entries for this row, in display order."""
        return [(_("Rename"), self.start_rename)]

    def on_activate(self) -> None:
        """Opens the row's own editor, if it has one."""

    # ── What this row supports as a drop target ──────────────────

    #: Whether the row can be dragged at all.
    draggable = False
    #: The kind of item this row moves, if any.
    movable: str | None = None
    #: The kinds of item this row can hold as children.
    holds: tuple[str, ...] = ()

    def accepts(self, source: "NodeRow") -> bool:
        """Whether *source* may be dropped into this row.

        A row says what it holds, so a drag never needs to know what
        kinds exist: it asks the row it is pointing at. Holding is a
        capability, not a fact about the row's current children: an
        empty step still takes parts.
        """
        return source.movable is not None and source.movable in self.holds

    def assignment_target(self):
        """The (workflow, step) a part dropped into this row joins.

        Rows that can hold parts answer this; the rest inherit None.
        """

    def owner_row(self):
        """The row this one sits inside, if it also has one on screen."""
        return self._host.find_row(self.spec.parent_uid or "")

    def section_row(self):
        """The section header whose list this row's position belongs to."""
        rows = list(self._host.rows())
        try:
            index = rows.index(self)
        except ValueError:
            return None
        for candidate in reversed(rows[: index + 1]):
            if candidate.spec.section is not None:
                return candidate
        return None

    def list_owner(self) -> "NodeRow | None":
        """The row that names the list this row's position belongs to.

        A row inside a container names that container. A row at the top
        level of a section has no parent row, so the section names the
        list: Parts and Operations are both top level, and without this
        they would look like the same list.
        """
        owner = self.owner_row()
        return owner if owner is not None else self.section_row()

    def holds_kind(self, kind: str) -> bool:
        """Whether the list this row's position belongs to takes *kind*.

        ``kind`` is a row's ``movable``. A container sets its own rule.
        The top level of a section is owned by the document rather than
        by a row, so the section's own list decides, and the section
        name lives on the header rather than on its children.
        """
        owner = self.list_owner()
        if owner is None:
            return False
        if owner.spec.section is not None:
            return node_registry.section_holds(owner.spec.section, kind)
        return kind in owner.holds

    def last_row(self):
        """The last row belonging to this row's block, itself included."""
        rows = list(self._host.rows())
        try:
            index = rows.index(self)
        except ValueError:
            return self
        last = self
        for row in rows[index + 1 :]:
            if row.spec.depth <= self.spec.depth:
                break
            last = row
        return last

    def next_sibling(self):
        """The row right after this one, if it has the same owner."""
        rows = list(self._host.rows())
        try:
            index = rows.index(self)
        except ValueError:
            return None
        if index + 1 >= len(rows):
            return None
        following = rows[index + 1]
        if following.owner_row() is not self.owner_row():
            return None
        if type(following) is not type(self):
            return None
        return following

    def can_land(self, zone) -> bool:
        """Whether this row could be dropped at *zone*.

        The marker is drawn only where the drop would really go, so a
        row that cannot be moved somewhere must say so before anything
        is highlighted.
        """
        return False

    def on_dropped(self, drag: "DragController", zone) -> bool:
        """Applies a drop of this row at the zone the pointer named.

        ``zone`` holds the row that will own the moved item and the item
        it lands in front of, so it names a position rather than a row.
        Returns whether the document accepted it.
        """
        return False

    def build_widgets(self, spec: NodeSpec) -> bool:
        """Builds a wholly custom row, reporting whether it did.

        Most rows are assembled from the parts the base declares. The
        section header and the empty-section hint are not: one is a
        header with two buttons, the other a single label. Returning True
        means the row set its own child and the base should stop.
        """
        return False

    # ── Layout ────────────────────────────────────────────────────

    def row_indent(self, spec: NodeSpec) -> int:
        """The start margin that puts this row at its depth."""
        return _ROW_MARGIN_START + spec.depth * _DEPTH_INDENT + self.lead_width

    def content_x(self, tree: Gtk.Widget) -> float | None:
        """Where this row's leading content starts, in the tree's space.

        This is what a pointer's x is compared against: left of it the
        pointer is beside the row rather than inside it. It comes from
        the widgets, not from a formula, because padding and the lead
        widget shift the content away from the row's own edge.
        """
        widget = self._lead if self._lead is not None else self._name_label
        if widget is None:
            position = self.translate_coordinates(tree, 0, 0)
            return None if position is None else position[0]
        position = widget.translate_coordinates(tree, 0, 0)
        return None if position is None else position[0]

    def row_margin_end(self, spec: NodeSpec) -> int:
        """The end margin, widened when the row skips a trailing column.

        A colored row keeps this margin even though its border sits on
        the panel edge: the border is drawn outside the content box, so
        dropping the margin here would shift this row's eye toggle away
        from the ones on uncolored rows.
        """
        return _ROW_MARGIN_END + self.trail_width

    def _build(self, spec: NodeSpec) -> None:
        """Builds the widget tree for *spec*.

        Called once from ``__init__`` and again from
        :meth:`apply_spec` when the row has to change structure.
        """
        self._remove_gestures()
        if self.build_widgets(spec):
            return

        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        box.add_css_class("rf-row")
        self._row_box = box
        box.set_margin_start(self.row_indent(spec))
        box.set_margin_end(self.row_margin_end(spec))
        self.set_child(box)
        self._update_classes(spec)
        if self.css_class:
            self.add_css_class(self.css_class)

        if not self.has_twisty and self.spec.icon:
            self._lead = self._build_leaf_icon()
            box.append(self._lead)
        elif self.has_twisty:
            self._twisty = self._build_twisty()
            box.append(self._twisty)
            self._lead = self._build_lead()
            box.append(self._lead)
        if spec.subtitle:
            text_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=1)
            text_box.set_hexpand(True)
            text_box.set_valign(Gtk.Align.CENTER)
            self._name_label = self._build_name()
            text_box.append(self._name_label)
            self._subtitle_label = self._build_subtitle()
            text_box.append(self._subtitle_label)
            box.append(text_box)
        else:
            self._name_label = self._build_name()
            box.append(self._name_label)
        self._detail_label = self._build_detail()
        box.append(self._detail_label)
        if self.has_active_toggle:
            self._active_button = self._build_active_toggle()
            box.append(self._active_button)
        self._pin_button = self._build_pin()
        box.append(self._pin_button)
        self._lock_button = self._build_lock()
        box.append(self._lock_button)
        if self.has_eye:
            self._eye_button = self._build_eye()
            box.append(self._eye_button)

        click = Gtk.GestureClick()
        click.set_button(1)
        click.connect("released", self._on_clicked)
        self.add_controller(click)

        context = Gtk.GestureClick()
        context.set_button(3)
        context.connect("pressed", self._on_context_pressed)
        self.add_controller(context)

        if self.hover_reporting:
            motion = Gtk.EventControllerMotion()
            motion.connect("enter", self._on_motion_enter)
            motion.connect("leave", self._on_motion_leave)
            self.add_controller(motion)

    def apply_spec(self, spec: NodeSpec) -> None:
        """Refreshes the row from a newly built spec.

        A row that keeps its shape is updated in place: labels, eye
        state, dimming and expansion. GTK keeps the focus and the scroll
        position, and the row object stays identical, so a selection
        anchor or an in-flight drag that refers to it keeps working.
        Only a structural change — a different kind, a different depth,
        or a subtitle that appeared or vanished — rebuilds the widgets.
        """
        if self._needs_rebuild(spec):
            self.set_child(None)
            self._name_label = None
            self._subtitle_label = None
            self._detail_label = None
            self._eye_button = None
            self._lock_button = None
            self._pin_button = None
            self._active_button = None
            self._twisty = None
            self._lead = None
            self._row_box = None
            self._title_label = None
            self._placeholder_label = None
            self._chevron_image = None
            self.spec = spec
            self._build(spec)
            return

        old = self.spec
        self.spec = spec
        self._update_classes(spec)
        if self._row_box is not None:
            self._row_box.set_margin_start(self.row_indent(spec))
            self._row_box.set_margin_end(self.row_margin_end(spec))
        if self._title_label is not None:
            self._title_label.set_text(spec.label)
        if self._placeholder_label is not None:
            self._placeholder_label.set_text(spec.label)
        if self._name_label is not None and not self._renaming:
            self._name_label.set_text(spec.label)
            self._name_label.set_visible(True)
        if self._subtitle_label is not None:
            self._subtitle_label.set_text(spec.subtitle)
        if self._detail_label is not None:
            self._detail_label.set_text(spec.detail)
            self._detail_label.set_visible(bool(spec.detail))
        self._update_lead(old, spec)
        self._update_chevron(old, spec)
        self._update_twisty(spec)
        self._update_eye(spec)
        self._update_lock(spec)
        self._update_pin(spec)
        self._update_active(spec)

    def _needs_rebuild(self, spec: NodeSpec) -> bool:
        """Whether *spec* changes the row's widget structure."""
        old = self.spec
        if old.kind != spec.kind:
            return True
        if bool(old.subtitle) != bool(spec.subtitle):
            return True
        return old.depth != spec.depth

    def _update_lead(self, old: NodeSpec, spec: NodeSpec) -> None:
        """Repaints the leading icon when the row's icon changed.

        The lead widget is built once, so without this a row keeps the
        icon it was first drawn with.
        """
        lead = self._lead
        if not isinstance(lead, Gtk.Box):
            return
        if old.icon == spec.icon:
            return
        child = lead.get_first_child()
        if child is not None:
            lead.remove(child)
        if spec.icon:
            image = get_icon(spec.icon)
            image.set_pixel_size(14)
            image.add_css_class("rf-icon")
            image.set_valign(Gtk.Align.CENTER)
            image.set_opacity(0.8)
            lead.append(image)

    def _update_chevron(self, old: NodeSpec, spec: NodeSpec) -> None:
        """Keeps a section's chevron in step with its fold state.

        A fold change swaps the icon, and the replacement is stored
        before the old image is dropped: holding the previous one made
        the next toggle paint a detached widget. A refresh that leaves
        the fold state alone keeps the image it already has.
        """
        image = self._chevron_image
        if image is None:
            return
        if old.expanded != spec.expanded:
            parent = image.get_parent()
            if isinstance(parent, Gtk.Button):
                image = self._build_chevron_image(spec)
                self._chevron_image = image
                parent.set_child(image)
        if spec.expanded:
            self._apply_section_accent(self)

    def _update_classes(self, spec: NodeSpec) -> None:
        self.set_selected(spec.selected)
        self._set_class("off", not spec.on)
        self._set_class("rf-workflow-disabled", spec.disabled)
        self._update_color_class(spec)

    def _update_color_class(self, spec: NodeSpec) -> None:
        """Keeps the trailing color border in step with the spec.

        A row can be recolored without being rebuilt, so the previous
        color's class has to come off before the new one goes on. The
        geometry class is separate because the border's width and the
        row's margins change with it.
        """
        self._set_class("rf-colored", bool(spec.color))
        wanted = color_border_class(spec.color) if spec.color else None
        for class_name in self.get_css_classes():
            if class_name.startswith("rf-color-") and class_name != wanted:
                self.remove_css_class(class_name)
        if wanted is not None:
            self.add_css_class(wanted)

    def _set_class(self, name: str, enabled: bool) -> None:
        if enabled:
            self.add_css_class(name)
        else:
            self.remove_css_class(name)

    def _update_twisty(self, spec: NodeSpec) -> None:
        if self._twisty is None:
            return
        button = self._twisty
        if spec.has_children:
            button.set_sensitive(True)
            button.set_opacity(1)
            _replace_icon(
                button,
                "go-down-symbolic"
                if spec.expanded
                else "chevron-right-symbolic",
                12,
            )
        else:
            button.set_sensitive(False)
            button.set_opacity(0)

    def _update_eye(self, spec: NodeSpec) -> None:
        button = self._eye_button
        if button is None:
            return
        if not spec.eye:
            button.set_visible(False)
            button.set_sensitive(False)
            return
        button.set_visible(True)
        button.set_sensitive(True)
        _replace_icon(
            button,
            "visibility-on-symbolic" if spec.on else "visibility-off-symbolic",
            14,
        )
        button.set_tooltip_text(_("Hide") if spec.on else _("Show"))

    def _update_lock(self, spec: NodeSpec) -> None:
        button = self._lock_button
        if button is None:
            return
        if not spec.lock:
            button.set_visible(False)
            button.set_sensitive(False)
            return
        button.set_visible(True)
        button.set_sensitive(True)
        _replace_icon(
            button,
            "lock-symbolic" if spec.locked else "lock-open-symbolic",
            14,
        )
        button.set_tooltip_text(_("Unlock") if spec.locked else _("Lock"))

    def _update_pin(self, spec: NodeSpec) -> None:
        button = self._pin_button
        if button is None:
            return
        if not spec.pin:
            button.set_visible(False)
            button.set_sensitive(False)
            return
        button.set_visible(True)
        button.set_sensitive(True)
        button.set_opacity(1.0 if spec.pinned else 0.4)
        button.set_tooltip_text(
            _("Stop keeping on top") if spec.pinned else _("Keep on top")
        )

    def _update_active(self, spec: NodeSpec) -> None:
        button = self._active_button
        if not isinstance(button, Gtk.ToggleButton):
            return
        if button.get_active() == spec.active:
            return
        # The user did not click; this is the model telling the row what
        # it now is. Writing the button fires "toggled", which would ask
        # the document to activate the setup the model just activated,
        # and that request refreshes the tree from inside its own build.
        self._updating_active = True
        try:
            button.set_active(spec.active)
        finally:
            self._updating_active = False

    def _on_motion_enter(self, controller, x, y):
        self._host.on_row_hover(self.spec, True)

    def _on_motion_leave(self, controller):
        self._host.on_row_hover(self.spec, False)

    def _remove_gestures(self) -> None:
        """Drops the gesture controllers a previous build attached.

        A row can be rebuilt in place when its shape changes; without
        this the new build would add a second click and a second
        context handler to the same widget and every click would be
        handled twice.
        """
        for controller in list(self.observe_controllers()):
            if isinstance(
                controller, (Gtk.GestureClick, Gtk.EventControllerMotion)
            ):
                self.remove_controller(controller)

    def _build_placeholder_row(self, spec: NodeSpec):
        """Builds a centered hint for an empty section."""
        self.add_css_class("rf-placeholder")
        label = Gtk.Label(label=spec.label, xalign=0.5)
        label.add_css_class("rf-placeholder-label")
        label.set_halign(Gtk.Align.CENTER)
        label.set_valign(Gtk.Align.CENTER)
        self.set_child(label)
        self._placeholder_label = label

    def _apply_section_accent(self, _row):
        """Colors an expanded section's chevron once it is themed."""
        image = self._chevron_image
        if image is None:
            return
        accent_class = accent_color_class(self)
        if accent_class:
            image.add_css_class(accent_class)

    def _build_section_row(self, spec: NodeSpec):
        """Builds an expander-group header for a top-level section."""
        self.add_css_class("rf-section")
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        box.add_css_class("rf-section-header")

        text_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        text_box.set_hexpand(True)
        text_box.set_valign(Gtk.Align.CENTER)
        title = Gtk.Label(label=spec.label, xalign=0)
        title.add_css_class("rf-section-title")
        title.set_ellipsize(Pango.EllipsizeMode.END)
        subtitle = Gtk.Label(label=spec.subtitle, xalign=0)
        subtitle.add_css_class("rf-section-subtitle")
        subtitle.set_ellipsize(Pango.EllipsizeMode.END)
        text_box.append(title)
        text_box.append(subtitle)
        box.append(text_box)
        self._title_label = title
        self._subtitle_label = subtitle

        actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        actions.set_valign(Gtk.Align.CENTER)

        plus = Gtk.Button(child=get_icon("add-symbolic"))
        plus.add_css_class("flat")
        plus.set_valign(Gtk.Align.CENTER)
        plus.set_size_request(28, 28)
        plus.set_tooltip_text(spec.add_tooltip)
        plus.connect("clicked", lambda button: self._host.on_section_add(spec))
        actions.append(plus)

        chevron = Gtk.Button()
        chevron.add_css_class("flat")
        chevron.set_valign(Gtk.Align.CENTER)
        chevron.set_size_request(28, 28)
        image = self._build_chevron_image(spec)
        self._chevron_image = image
        chevron.set_child(image)
        chevron.connect(
            "clicked",
            lambda button: self._host.on_twisty_toggled(spec),
        )
        actions.append(chevron)
        box.append(actions)

        self.set_child(box)
        click = Gtk.GestureClick()
        click.set_button(1)
        click.connect(
            "released",
            lambda gesture, n_press, x, y: self._host.on_twisty_toggled(spec),
        )
        text_box.add_controller(click)

    def _build_chevron_image(self, spec: NodeSpec) -> Gtk.Image:
        """Builds the section chevron that shows whether it is folded."""
        icon = (
            "go-down-symbolic" if spec.expanded else "chevron-right-symbolic"
        )
        image = get_icon(icon)
        image.set_pixel_size(24 if spec.expanded else 16)
        image.add_css_class("rf-section-chevron")
        return image

    def set_selected(self, selected: bool):
        """Updates the selection highlight without rebuilding the row."""
        if selected:
            self.add_css_class("selected-row")
        else:
            self.remove_css_class("selected-row")

    def _on_clicked(self, gesture, n_press, x, y):
        if not self.spec.selectable:
            return
        self.grab_focus()
        state = gesture.get_current_event_state()
        extend = bool(state & Gdk.ModifierType.SHIFT_MASK)
        toggle = bool(state & Gdk.ModifierType.CONTROL_MASK)
        if n_press == 2:
            self._host.on_row_double_clicked(
                self.spec, row=self, extend=extend, toggle=toggle
            )
        else:
            self._host.on_row_activated(
                self.spec, row=self, extend=extend, toggle=toggle
            )

    def _on_context_pressed(self, gesture, n_press, x, y):
        if not self.spec.selectable:
            return
        self._host.on_row_context_menu(self.spec, self, x, y)

    def _build_twisty(self) -> Gtk.Button:
        button = Gtk.Button()
        button.add_css_class("flat")
        button.set_valign(Gtk.Align.CENTER)
        if self.spec.has_children:
            icon = (
                "go-down-symbolic"
                if self.spec.expanded
                else "chevron-right-symbolic"
            )
            image = get_icon(icon)
            image.set_pixel_size(12)
            button.set_child(image)
            button.connect(
                "clicked",
                lambda b: self._host.on_twisty_toggled(self.spec),
            )
        else:
            button.set_sensitive(False)
            button.set_opacity(0)
        button.set_size_request(20, 20)
        return button

    def _build_leaf_icon(self) -> Gtk.Widget:
        """Shows a leaf node's icon in the expander column."""
        if not self.spec.icon:
            return Gtk.Box()
        image = get_icon(self.spec.icon)
        image.set_pixel_size(14)
        image.add_css_class("rf-icon")
        image.set_opacity(0.8)
        button = Gtk.Button(child=image)
        button.add_css_class("flat")
        button.set_valign(Gtk.Align.CENTER)
        button.set_can_focus(False)
        button.set_can_target(False)
        button.set_focus_on_click(False)
        return button

    def _build_lead(self) -> Gtk.Widget:
        """The slot before the name: the row's icon, if it has one.

        Color is no longer shown here. It rides on the row's trailing
        border, so a row can have both, which is what lets a workflow
        keep its icon and still carry a color.
        """
        lead = Gtk.Box()
        lead.set_size_request(16, 16)
        lead.set_valign(Gtk.Align.CENTER)
        if self.spec.icon:
            image = get_icon(self.spec.icon)
            image.set_pixel_size(14)
            image.add_css_class("rf-icon")
            image.set_valign(Gtk.Align.CENTER)
            image.set_opacity(0.8)
            lead.append(image)
        return lead

    def _build_name(self) -> Gtk.Label:
        name = Gtk.Label(label=self.spec.label, xalign=0)
        name.add_css_class("rf-name")
        name.set_ellipsize(Pango.EllipsizeMode.END)
        name.set_hexpand(True)
        return name

    def start_rename(self):
        """Replaces the name label with an inline entry.

        Enter or leaving the entry commits the new name through the
        owning tab; Escape cancels. The entry replaces the label in
        place, so the row keeps its layout while editing.
        """
        if not self.spec.selectable or self._name_label is None:
            return
        if self._renaming:
            return
        name_label = self._name_label
        parent = name_label.get_parent()
        if not isinstance(parent, Gtk.Box):
            return
        rename_label = self.spec.label
        entry = Gtk.Entry()
        entry.add_css_class("rf-rename")
        entry.set_text(rename_label)
        entry.set_hexpand(True)
        entry.set_valign(Gtk.Align.CENTER)

        committed = False

        def focus_entry(*_args):
            entry.grab_focus()
            entry.select_region(0, -1)

        def finish(rename: bool) -> bool:
            name = entry.get_text().strip()
            self._renaming = False
            entry.unparent()
            name_label.set_visible(True)
            if self._subtitle_label is not None:
                self._subtitle_label.set_visible(True)
            if rename and name and name != rename_label:
                self._host.on_row_renamed(self.spec, name)
            return GLib.SOURCE_REMOVE

        def commit(*_args):
            nonlocal committed
            if committed:
                return
            committed = True
            # The focus change that triggered this still manipulates the
            # entry; removing it right away corrupts GTK's focus
            # bookkeeping, so tear down once that change is complete.
            GLib.timeout_add(0, finish, True)

        def cancel(*_args):
            nonlocal committed
            if committed:
                return
            committed = True
            GLib.timeout_add(0, finish, False)

        entry.connect("activate", commit)
        focus = Gtk.EventControllerFocus()
        focus.connect("leave", lambda _c: commit())
        entry.add_controller(focus)

        def on_key_pressed(_controller, keyval, *_args):
            if keyval == Gdk.KEY_Escape:
                cancel()
                return True
            return False

        keys = Gtk.EventControllerKey()
        keys.connect("key-pressed", on_key_pressed)
        entry.add_controller(keys)

        # Inserting into a mapped parent maps the entry right away, so
        # the handlers must be in place before that.
        entry.connect("map", focus_entry)
        self._renaming = True
        parent.insert_child_after(entry, name_label)
        name_label.set_visible(False)
        if self._subtitle_label is not None:
            self._subtitle_label.set_visible(False)

    def _build_subtitle(self) -> Gtk.Label:
        subtitle = Gtk.Label(label=self.spec.subtitle, xalign=0)
        subtitle.add_css_class("rf-subtitle")
        subtitle.set_ellipsize(Pango.EllipsizeMode.END)
        subtitle.set_hexpand(True)
        return subtitle

    def _build_detail(self) -> Gtk.Label:
        detail = Gtk.Label(label=self.spec.detail, xalign=1)
        detail.add_css_class("rf-detail")
        detail.set_ellipsize(Pango.EllipsizeMode.END)
        detail.set_max_width_chars(24)
        detail.set_visible(bool(self.spec.detail))
        return detail

    def _build_active_toggle(self) -> Gtk.ToggleButton:
        button = Gtk.ToggleButton()
        button.add_css_class("flat")
        button.set_child(get_icon("check-symbolic"))
        button.set_valign(Gtk.Align.CENTER)
        button.set_active(self.spec.active)
        button.set_tooltip_text(_("Make this the active setup"))
        button.connect("toggled", self._on_active_toggled)
        return button

    def _on_active_toggled(self, button: Gtk.ToggleButton):
        if self._updating_active:
            return
        if button.get_active():
            self._host.on_setup_activated(self.spec)
            return
        # A setup cannot be deactivated directly: the document always
        # has an active setup. Restoring the button fires "toggled"
        # again, so suppress the handler for that write.
        self._updating_active = True
        try:
            button.set_active(True)
        finally:
            self._updating_active = False

    def _build_lock(self) -> Gtk.Button:
        button = Gtk.Button()
        button.add_css_class("flat")
        button.set_valign(Gtk.Align.CENTER)
        button.set_size_request(22, 22)
        if not self.spec.lock:
            button.set_visible(False)
            button.set_sensitive(False)
            return button
        _replace_icon(
            button,
            "lock-symbolic" if self.spec.locked else "lock-open-symbolic",
            14,
        )
        button.set_tooltip_text(
            _("Unlock") if self.spec.locked else _("Lock")
        )
        button.connect(
            "clicked", lambda b: self._host.on_lock_toggled(self.spec)
        )
        return button

    def _build_pin(self) -> Gtk.Button:
        button = Gtk.Button()
        button.add_css_class("flat")
        button.set_valign(Gtk.Align.CENTER)
        button.set_size_request(22, 22)
        if not self.spec.pin:
            button.set_visible(False)
            button.set_sensitive(False)
            return button
        image = get_icon("align-top-symbolic")
        image.set_pixel_size(14)
        button.set_child(image)
        button.set_opacity(1.0 if self.spec.pinned else 0.4)
        button.set_tooltip_text(
            _("Stop keeping on top") if self.spec.pinned else _("Keep on top")
        )
        button.connect(
            "clicked", lambda b: self._host.on_pin_toggled(self.spec)
        )
        return button

    def _build_eye(self) -> Gtk.Button:
        button = Gtk.Button()
        button.add_css_class("flat")
        button.set_valign(Gtk.Align.CENTER)
        button.set_size_request(22, 22)
        if not self.spec.eye:
            button.set_visible(False)
            button.set_sensitive(False)
            return button
        icon = (
            "visibility-on-symbolic"
            if self.spec.on
            else "visibility-off-symbolic"
        )
        image = get_icon(icon)
        image.set_pixel_size(14)
        button.set_child(image)
        button.set_tooltip_text(_("Hide") if self.spec.on else _("Show"))
        button.connect(
            "clicked", lambda b: self._host.on_eye_toggled(self.spec)
        )
        return button
