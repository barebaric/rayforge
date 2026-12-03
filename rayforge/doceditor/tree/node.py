"""The base row widget shared by all tree node types."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from gettext import gettext as _

from gi.repository import Gdk, Gio, GLib, Gtk, Pango

from ...ui_gtk.icons import get_icon
from ...ui_gtk.shared.gtk import apply_css
from ...ui_gtk.shared.gtk_color import accent_color_class
from ...ui_gtk.shared.tag import TagWidget
from .specs import NodeSpec

#: Edge length of the lead area that holds a row's icon.
_LEAD_SIZE = 16

#: Extra indent that lines a label up with a normal row's name, past the
#: twisty column and the icon column.
_NAME_INDENT = 60

#: Trailing inset that leaves room for a normal row's eye button.
_EYE_INSET = 28

#: Width of the right-hand border carrying a row's color.
_COLOR_BORDER_WIDTH = 4

_CSS = """
.rf-tree-list > row {
    background-color: transparent;
    border-radius: 6px;
    margin: 0 4px;
    padding: 0;
    border: none;
}
.rf-tree-list > row.rf-toplevel {
    margin-right: 0;
    border-top-right-radius: 0;
    border-bottom-right-radius: 0;
}
.rf-tree-list > row.rf-toplevel:hover {
    background-color: alpha(currentColor, 0.06);
}
.rf-tree-list > row.rf-toplevel:hover .rf-row {
    background-color: transparent;
}
.rf-tree-list > row.rf-toplevel.selected-row {
    background-color: alpha(@accent_bg_color, 0.25);
}
.rf-tree-list > row.rf-toplevel.selected-row .rf-row {
    background-color: transparent;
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
    padding: 5px 4px;
}
.rf-tree-list > row.rf-toplevel .rf-row {
    border-top-right-radius: 0;
    border-bottom-right-radius: 0;
}
.rf-tree-list > row.rf-setup .rf-row {
    padding: 4px 4px;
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
.rf-tree-list > row.rf-list-header {
    min-height: 0;
    padding: 0;
}
.rf-tree-list > row.rf-list-header:hover .rf-row {
    background-color: transparent;
}
.rf-tree-list > row.rf-list-header .rf-row {
    padding: 0 4px;
    min-height: 0;
}
.rf-tree-list > row.rf-list-header .rf-name {
    font-size: 82%;
    font-weight: 600;
    letter-spacing: 0.06em;
    opacity: 0.55;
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
.rf-tree-list > row.drop-above {
    box-shadow: inset 0 2px 0 @accent_bg_color;
}
.rf-tree-list > row.drop-below {
    box-shadow: inset 0 -2px 0 @accent_bg_color;
}
.rf-tree-list > row.drop-into {
    background-color: alpha(@accent_bg_color, 0.25);
}
.rf-tree-list > row.drop-into .rf-row {
    background-color: alpha(@accent_bg_color, 0.25);
}
.rf-duration {
    font-size: 93%;
    opacity: 0.6;
    font-variant-numeric: tabular-nums;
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


#: CSS classes generated per workflow color, keyed by the hex value.
_COLOR_CLASSES: dict[str, str] = {}


def color_border_class(color: str) -> str:
    """A CSS class drawing a right-hand border in the given hex color.

    Classes are generated once per color because the palette is user
    data, not something the static stylesheet can enumerate. The class
    name is derived from the hex value rather than :func:`hash`, which
    is salted per process and would otherwise name the same color
    differently on every run.
    """
    class_name = _COLOR_CLASSES.get(color)
    if class_name is not None:
        return class_name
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
    """Base class for all node rows.

    Subclasses build their :class:`NodeSpec` from a model item and pass
    it, together with the owning tab (``callbacks``), to this base. The
    callbacks object provides ``on_row_activated(spec, row, extend,
    toggle)``, ``on_row_double_clicked(spec, row, extend, toggle)``,
    ``on_eye_toggled(spec)``, ``on_twisty_toggled(spec)``,
    ``on_row_renamed(spec, name)``, ``on_row_hover(spec, hovered)``,
    ``on_section_add(spec)`` and ``on_setup_activated(spec)``. ``extend``
    reports a Shift-click and ``toggle`` a Ctrl-click; both are set for
    Ctrl+Shift-click.
    """

    def __init__(self, spec: NodeSpec, callbacks):
        super().__init__()
        apply_css(_CSS)
        self.spec = spec
        self._callbacks = callbacks
        if spec.kind == "section":
            self._build_section_row(spec)
            return
        if spec.kind == "placeholder":
            self._build_placeholder_row(spec)
            return
        if spec.kind == "workflow_list":
            self._build_list_header_row(spec)
            return

        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        box.add_css_class("rf-row")
        margin_start = 6 + spec.depth * 16
        margin_end = 6
        if spec.kind == "feature":
            # Align with the part's name and leave room where the eye
            # icon sits on normal rows.
            margin_start += _NAME_INDENT
            margin_end += _EYE_INSET
        if spec.kind == "workflow" and spec.depth == 0:
            # The color border sits on the panel edge, so only the
            # border's side loses its margin. The row carries its own
            # background so hover and selection span its full width.
            margin_end = 0
            self.add_css_class("rf-toplevel")
        box.set_margin_start(margin_start)
        box.set_margin_end(margin_end)
        if spec.color:
            self.add_css_class(color_border_class(spec.color))
        self.set_child(box)
        if spec.selected:
            self.add_css_class("selected-row")
        if not spec.on:
            self.add_css_class("off")
        if spec.kind == "feature":
            self.add_css_class("rf-feature")
        elif spec.kind == "placeholder":
            self.add_css_class("rf-placeholder")
        elif spec.kind == "setup":
            self.add_css_class("rf-setup")
        elif spec.kind == "workflow":
            self.add_css_class("rf-workflow-row")
        elif spec.kind == "workflow_list":
            self.add_css_class("rf-list-header")
        if spec.disabled:
            self.add_css_class("rf-workflow-disabled")

        if spec.kind in ("setup", "stock"):
            box.append(self._build_leaf_icon())
        elif spec.kind != "feature":
            box.append(self._build_twisty())
            box.append(self._build_lead())
        self._subtitle_label: Gtk.Label | None = None
        title_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self._name_label = self._build_name()
        if spec.tag:
            self._name_label.set_hexpand(False)
        title_row.append(self._name_label)
        if spec.tag:
            title_row.append(self._build_tag())
            filler = Gtk.Box()
            filler.set_hexpand(True)
            title_row.append(filler)
        else:
            self._name_label.set_hexpand(True)
        if spec.subtitle:
            text_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=1)
            text_box.set_hexpand(True)
            text_box.set_valign(Gtk.Align.CENTER)
            text_box.append(title_row)
            self._subtitle_label = self._build_subtitle()
            text_box.append(self._subtitle_label)
            box.append(text_box)
        else:
            box.append(title_row)
        box.append(self._build_detail())
        box.append(self._build_duration())
        if spec.kind == "setup":
            box.append(self._build_active_toggle())
        elif spec.kind != "feature":
            box.append(self._build_eye())

        click = Gtk.GestureClick()
        click.set_button(1)
        click.connect("released", self._on_clicked)
        self.add_controller(click)

        context = Gtk.GestureClick()
        context.set_button(3)
        context.connect("pressed", self._on_context_pressed)
        self.add_controller(context)

        if spec.kind == "group":
            motion = Gtk.EventControllerMotion()
            motion.connect("enter", self._on_motion_enter)
            motion.connect("leave", self._on_motion_leave)
            self.add_controller(motion)

    def _on_motion_enter(self, controller, x, y):
        self._callbacks.on_row_hover(self.spec, True)

    def _on_motion_leave(self, controller):
        self._callbacks.on_row_hover(self.spec, False)

    def _build_list_header_row(self, spec: NodeSpec):
        """Builds a compact, non-interactive label inside a list.

        The label lines up with the names of the rows it groups, which
        is the same offset feature rows use: past the twisty column and
        the icon column of a normal row.
        """
        self.add_css_class("rf-list-header")
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        box.add_css_class("rf-row")
        box.set_margin_start(6 + spec.depth * 16 + _NAME_INDENT)
        box.set_margin_end(6)
        self._name_label = self._build_name()
        box.append(self._name_label)
        self.set_child(box)

    def _build_placeholder_row(self, spec: NodeSpec):
        """Builds a centered hint for an empty section."""
        self.add_css_class("rf-placeholder")
        label = Gtk.Label(label=spec.label, xalign=0.5)
        label.add_css_class("rf-placeholder-label")
        label.set_halign(Gtk.Align.CENTER)
        label.set_valign(Gtk.Align.CENTER)
        self.set_child(label)

    def _apply_section_accent(self, _row, image: Gtk.Image):
        """Colors an expanded section's chevron once it is themed."""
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

        actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        actions.set_valign(Gtk.Align.CENTER)

        plus = Gtk.Button(child=get_icon("add-symbolic"))
        plus.add_css_class("flat")
        plus.set_valign(Gtk.Align.CENTER)
        plus.set_size_request(28, 28)
        plus.set_tooltip_text(spec.add_tooltip)
        plus.connect(
            "clicked", lambda button: self._callbacks.on_section_add(spec)
        )
        actions.append(plus)

        chevron = Gtk.Button()
        chevron.add_css_class("flat")
        chevron.set_valign(Gtk.Align.CENTER)
        chevron.set_size_request(28, 28)
        icon = (
            "go-down-symbolic" if spec.expanded else "chevron-right-symbolic"
        )
        image = get_icon(icon)
        image.set_pixel_size(24 if spec.expanded else 16)
        image.add_css_class("rf-section-chevron")
        if spec.expanded:
            self.connect("map", self._apply_section_accent, image)
        chevron.set_child(image)
        chevron.connect(
            "clicked",
            lambda button: self._callbacks.on_twisty_toggled(spec),
        )
        actions.append(chevron)
        box.append(actions)

        self.set_child(box)
        click = Gtk.GestureClick()
        click.set_button(1)
        click.connect(
            "released",
            lambda gesture, n_press, x, y: self._callbacks.on_twisty_toggled(
                spec
            ),
        )
        text_box.add_controller(click)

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
            self._callbacks.on_row_double_clicked(
                self.spec, row=self, extend=extend, toggle=toggle
            )
        else:
            self._callbacks.on_row_activated(
                self.spec, row=self, extend=extend, toggle=toggle
            )

    def _on_context_pressed(self, gesture, n_press, x, y):
        if not self.spec.selectable:
            return
        self._callbacks.on_row_context_menu(self.spec, self, x, y)

    def _build_twisty(self) -> Gtk.Widget:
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
                lambda b: self._callbacks.on_twisty_toggled(self.spec),
            )
        else:
            button.set_sensitive(False)
            button.set_opacity(0)
        button.set_size_request(_LEAD_SIZE, _LEAD_SIZE)
        return button

    def _build_leaf_icon(self) -> Gtk.Widget:
        """Shows a leaf node's icon in the expander column."""
        if not self.spec.icon:
            return Gtk.Box()
        image = get_icon(self.spec.icon)
        image.set_pixel_size(self.spec.icon_size)
        image.add_css_class("rf-icon")
        image.set_opacity(0.8)
        button = Gtk.Button(child=image)
        button.add_css_class("flat")
        button.set_valign(Gtk.Align.CENTER)
        size = max(self.spec.icon_size, _LEAD_SIZE)
        button.set_size_request(size, size)
        button.set_can_focus(False)
        button.set_can_target(False)
        button.set_focus_on_click(False)
        return button

    def _build_lead(self) -> Gtk.Widget:
        lead = Gtk.Box()
        size = max(self.spec.icon_size, _LEAD_SIZE)
        lead.set_size_request(size, size)
        lead.set_valign(Gtk.Align.CENTER)
        if self.spec.icon:
            image = get_icon(self.spec.icon)
            image.set_pixel_size(self.spec.icon_size)
            image.add_css_class("rf-icon")
            image.set_valign(Gtk.Align.CENTER)
            image.set_opacity(0.8)
            lead.append(image)
        return lead

    def _build_name(self) -> Gtk.Widget:
        name = Gtk.Label(label=self.spec.label, xalign=0)
        name.add_css_class("rf-name")
        name.set_ellipsize(Pango.EllipsizeMode.END)
        name.set_hexpand(True)
        return name

    def _build_tag(self) -> Gtk.Widget:
        tag = TagWidget(active=False)
        tag.set_valign(Gtk.Align.CENTER)
        tag.set_spacing(4)
        tag.append(Gtk.Label(label=self.spec.tag))
        return tag

    def start_rename(self):
        """Replaces the name label with an inline entry.

        Enter or leaving the entry commits the new name through the
        owning tab; Escape cancels. The entry replaces the label in
        place, so the row keeps its layout while editing.
        """
        if not self.spec.selectable:
            return
        parent = self._name_label.get_parent()
        if not isinstance(parent, Gtk.Box):
            return
        entry = Gtk.Entry()
        entry.add_css_class("rf-rename")
        entry.set_text(self.spec.label)
        entry.set_hexpand(True)
        entry.set_valign(Gtk.Align.CENTER)

        committed = False

        def focus_entry(*_args):
            entry.grab_focus()
            entry.select_region(0, -1)

        def finish(rename: bool) -> bool:
            name = entry.get_text().strip()
            entry.unparent()
            self._name_label.set_visible(True)
            if self._subtitle_label is not None:
                self._subtitle_label.set_visible(True)
            if rename and name and name != self.spec.label:
                self._callbacks.on_row_renamed(self.spec, name)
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
        parent.insert_child_after(entry, self._name_label)
        self._name_label.set_visible(False)
        if self._subtitle_label is not None:
            self._subtitle_label.set_visible(False)

    def _build_subtitle(self) -> Gtk.Label:
        subtitle = Gtk.Label(label=self.spec.subtitle, xalign=0)
        subtitle.add_css_class("rf-subtitle")
        subtitle.set_ellipsize(Pango.EllipsizeMode.END)
        subtitle.set_hexpand(True)
        return subtitle

    def _build_detail(self) -> Gtk.Widget:
        detail = Gtk.Label(label=self.spec.detail, xalign=1)
        detail.add_css_class("rf-detail")
        detail.set_ellipsize(Pango.EllipsizeMode.END)
        detail.set_max_width_chars(24)
        detail.set_visible(bool(self.spec.detail))
        return detail

    def _build_duration(self) -> Gtk.Widget:
        duration = Gtk.Label(label=self.spec.duration, xalign=1)
        duration.add_css_class("rf-duration")
        duration.set_visible(bool(self.spec.duration))
        return duration

    def _build_active_toggle(self) -> Gtk.Widget:
        button = Gtk.ToggleButton()
        button.add_css_class("flat")
        button.set_child(get_icon("check-symbolic"))
        button.set_valign(Gtk.Align.CENTER)
        button.set_active(self.spec.active)
        button.set_tooltip_text(_("Make this the active setup"))
        button.connect("toggled", self._on_active_toggled)
        return button

    def _on_active_toggled(self, button: Gtk.ToggleButton):
        if button.get_active():
            self._callbacks.on_setup_activated(self.spec)
        else:
            button.set_active(True)

    def _build_eye(self) -> Gtk.Widget:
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
            "clicked", lambda b: self._callbacks.on_eye_toggled(self.spec)
        )
        return button
