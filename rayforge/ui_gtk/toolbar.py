import logging
from gettext import gettext as _

from blinker import Signal
from gi.repository import Gdk, Gtk

from .action_registry import action_registry
from .icons import get_icon
from .shared.overflow_bar import OverflowBar
from .shared.splitbutton import SplitMenuButton
from .shared.undo_button import RedoButton, UndoButton
from .sim3d import initialized as canvas3d_initialized

logger = logging.getLogger(__name__)


class MainToolbar(OverflowBar):
    """
    The main application toolbar.
    Connects its buttons to Gio.Actions for centralized control.
    """

    def __init__(self, **kwargs):
        super().__init__(spacing=6, **kwargs)
        # Signals for View-State controls (not app actions)
        self.machine_warning_clicked = Signal()

        self.set_margin_bottom(2)
        self.set_margin_top(2)
        self.set_margin_start(12)
        self.set_margin_end(12)

        # File related buttons (open, save, import, export)
        self.open_button = Gtk.Button(child=get_icon("open-symbolic"))
        self.open_button.set_tooltip_text(_("Open Project"))
        self.open_button.set_action_name("win.open")
        self.append(
            self.open_button,
            priority=105,
            icon_name="open-symbolic",
            action_name="win.open",
        )

        self.save_button = Gtk.Button(child=get_icon("save-symbolic"))
        self.save_button.set_tooltip_text(_("Save"))
        self.save_button.set_action_name("win.save")
        self.append(
            self.save_button,
            priority=95,
            icon_name="save-symbolic",
            action_name="win.save",
        )

        self.save_as_button = Gtk.Button(child=get_icon("save-as-symbolic"))
        self.save_as_button.set_tooltip_text(_("Save As..."))
        self.save_as_button.set_action_name("win.save-as")
        self.append(
            self.save_as_button,
            priority=60,
            icon_name="save-as-symbolic",
            action_name="win.save-as",
        )

        open_button = Gtk.Button(child=get_icon("download-symbolic"))
        open_button.set_tooltip_text(_("Import image"))
        open_button.set_action_name("win.import")
        self.append(
            open_button,
            priority=65,
            icon_name="download-symbolic",
            action_name="win.import",
        )

        self.export_button = Gtk.Button(child=get_icon("export-symbolic"))
        self.export_button.set_tooltip_text(_("Generate G-code"))
        self.export_button.set_action_name("win.export")
        self.append(
            self.export_button,
            priority=90,
            icon_name="export-symbolic",
            action_name="win.export",
        )

        # Undo/Redo Buttons
        sep = Gtk.Separator(orientation=Gtk.Orientation.VERTICAL)
        self.append(sep, is_separator=True)

        self.undo_button = UndoButton()
        self.undo_button.set_tooltip_text(_("Undo"))
        self.undo_button.set_action_name("win.undo")
        self.append(
            self.undo_button,
            priority=99,
            icon_name="undo-symbolic",
            action_name="win.undo",
            label_source=self.undo_button.main_button,
        )

        self.redo_button = RedoButton()
        self.redo_button.set_tooltip_text(_("Redo"))
        self.redo_button.set_action_name("win.redo")
        self.append(
            self.redo_button,
            priority=98,
            icon_name="redo-symbolic",
            action_name="win.redo",
            label_source=self.redo_button.main_button,
        )

        # Add a button to open the 3D preview window.
        view_3d_button = Gtk.ToggleButton(child=get_icon("3d-symbolic"))
        view_3d_button.set_action_name("win.show_3d_view")
        view_3d_button.set_sensitive(canvas3d_initialized)
        if not canvas3d_initialized:
            view_3d_button.set_tooltip_text(
                _("3D view disabled (missing dependencies like PyOpenGL)")
            )
        else:
            view_3d_button.set_tooltip_text(_("Show 3D Preview"))
        self.append(
            view_3d_button,
            priority=65,
            icon_name="3d-symbolic",
            action_name="win.show_3d_view",
        )

        self.recalculate_button = Gtk.Button(
            child=get_icon("refresh-symbolic"),
        )
        self.recalculate_button.set_tooltip_text(
            _("Recalculate (Shift+Click to force)")
        )
        self.recalculate_button.connect(
            "clicked", self._on_recalculate_clicked
        )
        recalc_gesture = Gtk.GestureClick.new()
        recalc_gesture.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        recalc_gesture.connect("pressed", self._on_recalculate_pressed)
        self.recalculate_button.add_controller(recalc_gesture)
        self.append(
            self.recalculate_button,
            priority=90,
            icon_name="refresh-symbolic",
            callback=lambda: self._activate_recalculate(),
        )
        self._recalculate_force = False

        # Add a button to toggle the control panel.
        self.bottom_panel_button = Gtk.ToggleButton()
        self.bottom_panel_button.set_child(get_icon("jog-symbolic"))
        self.bottom_panel_button.set_active(False)
        self.bottom_panel_button.set_tooltip_text(_("Toggle bottom panel"))
        self.bottom_panel_button.set_action_name("win.toggle_bottom_panel")
        self.append(
            self.bottom_panel_button,
            priority=60,
            icon_name="jog-symbolic",
            action_name="win.toggle_bottom_panel",
        )

        # Arrangement buttons (Consolidated Dropdown)
        sep = Gtk.Separator(orientation=Gtk.Orientation.VERTICAL)
        self.append(sep, is_separator=True)

        self.arrange_actions = self._build_arrange_actions()
        self.arrange_menu_button = SplitMenuButton(
            actions=self.arrange_actions
        )
        self.arrange_menu_button.set_tooltip_text(_("Arrange selection"))
        self.append(
            self.arrange_menu_button,
            priority=55,
            icon_name="align-horizontal-center-symbolic",
            action_name="win.align-h-center",
            label_source=self.arrange_menu_button.main_button,
        )

        # Tabbing buttons (Split Dropdown)
        tab_actions = [
            (
                _("Add Equidistant Tabs…"),
                "tabs-equidistant-symbolic",
                "win.add-tabs-equidistant",
            ),
            (
                _("Add Cardinal Tabs (N,S,E,W)"),
                "compass-symbolic",
                "win.add-tabs-cardinal",
            ),
        ]
        self.tab_menu_button = SplitMenuButton(actions=tab_actions)
        self.tab_menu_button.set_tooltip_text(_("Add Tabs to selection"))
        self.append(
            self.tab_menu_button,
            priority=50,
            icon_name="tabs-equidistant-symbolic",
            action_name="win.add-tabs-equidistant",
            label_source=self.tab_menu_button.main_button,
        )

        # Control buttons: home, send, pause, stop
        sep = Gtk.Separator(orientation=Gtk.Orientation.VERTICAL)
        self.append(sep, is_separator=True)

        self.home_button = Gtk.Button(child=get_icon("home-symbolic"))
        self.home_button.set_tooltip_text(_("Home the machine"))
        self.home_button.set_action_name("win.machine-home")
        self.append(
            self.home_button,
            priority=95,
            icon_name="home-symbolic",
            action_name="win.machine-home",
        )

        frame_actions = [
            (
                _("Frame"),
                "frame-symbolic",
                "win.machine-frame",
            ),
            (
                _("Frame with Overscan"),
                "frame-symbolic",
                "win.machine-frame-overscan",
            ),
            (
                _("Frame Outline"),
                "frame-outline-symbolic",
                "win.machine-frame-outline",
            ),
            (
                _("Frame Outline with Overscan"),
                "frame-outline-symbolic",
                "win.machine-frame-outline-overscan",
            ),
        ]
        self.frame_menu_button = SplitMenuButton(actions=frame_actions)
        self.frame_menu_button.set_tooltip_text(_("Frame the job"))
        self.append(
            self.frame_menu_button,
            priority=90,
            icon_name="frame-symbolic",
            action_name="win.machine-frame",
            label_source=self.frame_menu_button.main_button,
        )

        self.send_button = Gtk.Button(child=get_icon("send-symbolic"))
        self.send_button.set_tooltip_text(_("Send to machine"))
        self.send_button.set_action_name("win.machine-send")
        self.append(
            self.send_button,
            priority=100,
            icon_name="send-symbolic",
            action_name="win.machine-send",
        )

        self.hold_on_icon = get_icon("play-arrow-symbolic")
        self.hold_off_icon = get_icon("pause-symbolic")
        self.hold_button = Gtk.ToggleButton()
        self.hold_button.set_child(self.hold_off_icon)
        self.hold_button.set_tooltip_text(_("Pause machine"))
        self.hold_button.set_action_name("win.machine-hold")
        self.append(
            self.hold_button,
            priority=98,
            icon_name="pause-symbolic",
            action_name="win.machine-hold",
        )

        self.cancel_button = Gtk.Button(child=get_icon("stop-symbolic"))
        self.cancel_button.set_tooltip_text(_("Cancel running job"))
        self.cancel_button.set_action_name("win.machine-cancel")
        self.append(
            self.cancel_button,
            priority=105,
            icon_name="stop-symbolic",
            action_name="win.machine-cancel",
        )

        self.clear_alarm_button = Gtk.Button(
            child=get_icon("clear-alarm-symbolic")
        )
        self.clear_alarm_button.set_tooltip_text(
            _("Clear machine alarm (unlock)")
        )
        self.clear_alarm_button.set_action_name("win.machine-clear-alarm")
        self.append(
            self.clear_alarm_button,
            priority=80,
            icon_name="clear-alarm-symbolic",
            action_name="win.machine-clear-alarm",
        )

        self.focus_on_icon = get_icon("laser-on-symbolic")
        self.focus_off_icon = get_icon("laser-off-symbolic")
        self.focus_button = Gtk.ToggleButton()
        self.focus_button.set_child(self.focus_on_icon)
        self.focus_button.set_tooltip_text(_("Toggle focus laser"))
        self.focus_button.set_action_name("win.toggle-focus")
        self.focus_button.connect("toggled", self._on_focus_toggled)
        self.append(
            self.focus_button,
            priority=70,
            icon_name="laser-off-symbolic",
            action_name="win.toggle-focus",
        )

        # Add clickable warning for misconfigured machine
        self.machine_warning_box = Gtk.Box(spacing=6)
        self.machine_warning_box.set_margin_end(12)
        warning_icon = get_icon("warning-symbolic")
        self.warning_label = Gtk.Label(label=_("Machine not fully configured"))
        self.warning_label.add_css_class("warning-label")
        self.machine_warning_box.append(warning_icon)
        self.machine_warning_box.append(self.warning_label)
        self.machine_warning_box.set_tooltip_text(
            _("Machine driver is missing required settings. Click to edit.")
        )
        self.machine_warning_box.set_visible(False)
        warning_click = Gtk.GestureClick.new()
        warning_click.connect(
            "pressed", lambda *_: self.machine_warning_clicked.send(self)
        )
        self.machine_warning_box.add_controller(warning_click)
        self.append(
            self.machine_warning_box,
            priority=110,
            icon_name="warning-symbolic",
            callback=self._on_overflow_warning_clicked,
            label_source=self.warning_label,
        )

        # Connect to action registry changes for dynamic toolbar updates
        action_registry.changed.connect(self._on_action_registry_changed)

    def _on_recalculate_pressed(self, gesture, n_press, x, y):
        self._recalculate_force = bool(
            gesture.get_current_event_state() & Gdk.ModifierType.SHIFT_MASK
        )

    def _activate_recalculate(self):
        self.activate_action("win.recalculate", None)

    def _on_overflow_warning_clicked(self):
        self.machine_warning_clicked.send(self)

    def _on_recalculate_clicked(self, button):
        force = self._recalculate_force
        self._recalculate_force = False
        action_name = "win.force-recalculate" if force else "win.recalculate"
        self.activate_action(action_name, None)

    def _build_arrange_actions(self):
        """Build the list of arrange actions including registered layouts."""
        arrange_actions = [
            (
                _("Center Horizontally"),
                "align-horizontal-center-symbolic",
                "win.align-h-center",
            ),
            (
                _("Center Vertically"),
                "align-vertical-center-symbolic",
                "win.align-v-center",
            ),
            (_("Align Left"), "align-left-symbolic", "win.align-left"),
            (_("Align Right"), "align-right-symbolic", "win.align-right"),
            (_("Align Top"), "align-top-symbolic", "win.align-top"),
            (_("Align Bottom"), "align-bottom-symbolic", "win.align-bottom"),
            (
                _("Spread Horizontally"),
                "distribute-horizontal-symbolic",
                "win.spread-h",
            ),
            (
                _("Spread Vertically"),
                "distribute-vertical-symbolic",
                "win.spread-v",
            ),
            (
                _("Flip Horizontal"),
                "flip-horizontal-symbolic",
                "win.flip-horizontal",
            ),
            (
                _("Flip Vertical"),
                "flip-vertical-symbolic",
                "win.flip-vertical",
            ),
        ]
        for info in action_registry.get_toolbar_items("arrange"):
            if info.label:
                icon = info.icon_name or "auto-layout-symbolic"
                arrange_actions.append(
                    (
                        info.label,
                        icon,
                        f"win.{info.action_name}",
                    )
                )
        return arrange_actions

    def _on_action_registry_changed(self, sender):
        """Handle action registry changes by refreshing arrange menu."""
        self.arrange_actions = self._build_arrange_actions()
        self.arrange_menu_button.update_actions(self.arrange_actions)

    def _on_focus_toggled(self, button: Gtk.ToggleButton):
        """Callback to update the focus icon when the button's
        state changes for any reason (user click or action state change)."""
        if button.get_active():
            button.set_child(self.focus_off_icon)
        else:
            button.set_child(self.focus_on_icon)

    def set_machine_warning(
        self,
        error_title: str,
        error_code: int | None = None,
        error_description: str = "",
    ):
        """
        Update the machine warning label with title, code and description.

        *error_code* is omitted for warnings that have no numeric code.
        """
        if error_code is None:
            self.warning_label.set_label(error_title)
        else:
            self.warning_label.set_label(f"{error_title} ({error_code})")
        self.machine_warning_box.set_tooltip_text(error_description)
