import asyncio
import logging
import webbrowser
from collections.abc import Callable, Coroutine
from concurrent.futures import Future
from gettext import gettext as _
from pathlib import Path
from typing import Any, cast

from gi.repository import Adw, Gio, GLib, Gtk

from .. import __version__, const
from ..context import get_context
from ..core.addon_mgr.activation import ActivationReason
from ..core.addon_mgr.update_cmd import UpdateCommand
from ..core.asset_registry import asset_type_registry
from ..core.group import Group
from ..core.item import DocItem
from ..core.registration import call_registration_hooks
from ..core.setup import Setup
from ..core.stock import StockItem
from ..core.undo import Command, HistoryManager
from ..core.workflow import Workflow
from ..core.workpiece import WorkPiece
from ..doceditor.editor import DocEditor
from ..doceditor.tree.sidebar import Sidebar
from ..machine.cmd import MachineCmd
from ..machine.driver import find_driver_cls
from ..machine.driver.driver import DeviceState, DeviceStatus
from ..machine.driver.dummy import NoDeviceDriver
from ..machine.job_status import JobKind, JobOutcome
from ..machine.models.machine import Machine
from ..machine.sanity import CheckMode, SanityChecker
from ..machine.transport import TransportStatus
from ..pipeline.artifact import JobArtifact
from ..pipeline.artifact.encoded import MachineCodeOpMap
from ..pipeline.artifact.handle import BaseArtifactHandle
from ..shared.tasker import task_mgr
from ..shared.util.time_format import format_hours_to_hm
from ..updater import AppUpdateChecker
from ..usage import get_usage_tracker
from .about import AboutDialog
from .action_registry import action_registry
from .actions import (
    SHORTCUTS,
    ActionManager,
    action_extension_registry,
)
from .canvas import CanvasElement
from .canvas2d.drag_drop_cmd import DragDropCmd
from .canvas2d.elements.stock import StockElement
from .canvas2d.surface import WorkSurface
from .debug_log_dialog import DebugLogDialog
from .doceditor import file_dialogs
from .doceditor.bottom_panel import BottomPanel
from .doceditor.import_handler import start_interactive_import
from .doceditor.item_properties import DocItemPropertiesWidget
from .doceditor.missing_features_dialog import MissingFeaturesDialog
from .doceditor.property_providers import register_builtin_providers
from .doceditor.source_reload import SourceReloadMonitor
from .machine.machine_dropdown import MachineDropdown
from .machine.profile_review_dialog import (
    ProfileReviewDialog,
    SchemaReviewDialog,
)
from .machine.settings_dialog import MachineSettingsDialog
from .machine.unified_wizard import UnifiedWizard
from .main_menu import MainMenu
from .project_cmd import ProjectCmd
from .settings.settings_dialog import SettingsWindow
from .shared.gtk import (
    apply_css,
    get_monitor_geometry,
    report_dialog_error,
)
from .shared.pointer_alignment_dialog import PointerAlignmentDialog
from .shared.progress_bar import ProgressBar
from .shared.sanity_check_dialog import SanityCheckDialog
from .shared.time_estimate_overlay import TimeEstimateOverlay
from .shared.usage_consent_dialog import UsageConsentDialog
from .shared.visibility_overlay import VisibilityOverlay
from .sim3d import Canvas3D
from .sim3d import initialized as canvas3d_initialized
from .sim3d.camera import ViewDirection
from .sim3d.playback_overlay import PlaybackOverlay
from .sim3d.viewport import ViewportConfig
from .toolbar import MainToolbar
from .view_mode_cmd import ViewModeCmd

logger = logging.getLogger(__name__)

# Horizontal space reserved for the right panel when it is shown
RIGHT_PANEL_OVERLAY_MARGIN = 454
DEFAULT_OVERLAY_MARGIN = 6


css = """
.right-panel-overlay {
    background-color: transparent;
    border-radius: 8px;
    margin: 6px 12px 40px 6px;
}

.status-message-overlay {
    background-color: @theme_bg_color;
    border-radius: 6px;
    padding: 4px 10px;
    box-shadow: 0 2px 6px alpha(black, 0.15);
}

.in-header-menubar {
    margin-left: 6px;
    box-shadow: none;
}

.in-header-menubar item {
    padding: 6px 12px 6px 12px;
}

.menu separator {
    border-top: 1px solid @borders;
    margin-top: 5px;
    margin-bottom: 5px;
}

.warning-label {
    color: @warning_color;
    font-weight: bold;
}

dropdown.machine-dropdown button {
    padding-top: 2px;
    padding-bottom: 2px;
}
"""


class CappedWidthBox(Gtk.Box):
    """A Gtk.Box whose natural width is capped to a maximum value."""

    def __init__(self, max_natural_width: int, **kwargs):
        super().__init__(**kwargs)
        self._max_natural_width = max_natural_width

    def do_measure(self, orientation, for_size):
        minimum, natural, min_baseline, nat_baseline = super().do_measure(
            orientation, for_size
        )
        if orientation == Gtk.Orientation.HORIZONTAL:
            minimum = min(minimum, self._max_natural_width)
            natural = min(natural, self._max_natural_width)
        return minimum, natural, min_baseline, nat_baseline


class MainWindow(Adw.ApplicationWindow):
    ETA_UPDATE_INTERVAL_MS = 1000

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.set_title(const.APP_NAME)
        self._current_machine: Machine | None = None  # For signal handling
        self._eta_timeout_id: int | None = None
        self._last_bottom_panel_height = 200
        self._saved_bottom_panel_visible = False
        self._saved_sidebar_visible = False
        self._old_doc = None  # Track previous document for signal reconnection
        self._sidebar_item: DocItem | None = None
        self._sidebar_selecting_canvas = False
        self._canvas_selection_uids: set[str] = set()
        self._empty_selection_source_id: int = 0
        self._3d_scene_update_source_id: int | None = None
        self._recent_manager_handler_id: int = 0
        self.canvas3d: Canvas3D | None = None
        self._canvas3d_vis_overlay: VisibilityOverlay | None = None
        self._surface_vis_overlay: VisibilityOverlay | None = None
        self._canvas3d_time_overlay: TimeEstimateOverlay | None = None
        self._is_syncing_3d = False
        self._setup_wizard: UnifiedWizard | None = None
        self._setup_wizard_completed = True
        self._machine_settings_dialog: MachineSettingsDialog | None = None

        # The ToastOverlay will wrap the main content box
        self.toast_overlay = Adw.ToastOverlay()
        self.set_content(self.toast_overlay)
        # Track active toasts so they can be cleared programmatically
        self._active_toasts: list[Adw.Toast] = []

        # The main content box is now the child of the ToastOverlay
        vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.toast_overlay.set_child(vbox)

        # Create the central document editor. This now owns the Doc and
        # Pipeline.
        context = get_context()
        self.doc_editor = DocEditor(task_mgr, context)
        context.addon_mgr.addon_state_changed.connect(
            self._on_addon_state_changed
        )
        self.machine_cmd = MachineCmd(self.doc_editor)
        self.machine_cmd.job_started.connect(self._on_job_started)
        self.machine_cmd.job_finished.connect(
            self.doc_editor.job_counter.on_job_finished
        )
        self.machine_cmd.job_finished.connect(self._on_job_result)

        # Instantiate and connect the UpdateCommand's notification signal
        self.update_cmd = UpdateCommand(task_mgr, context)
        self.update_cmd.notification_requested.connect(
            self._on_editor_notification
        )

        # Instantiate the app version update checker
        self.app_update_checker = AppUpdateChecker(
            task_mgr, context, on_update_requested=self._prompt_app_update
        )
        self.app_update_checker.notification_requested.connect(
            self._on_editor_notification
        )

        # Instantiate UI-specific command handlers
        self.view_cmd = ViewModeCmd(self.doc_editor, self)
        self.project_cmd = ProjectCmd(self, self.doc_editor)
        self.source_reload = SourceReloadMonitor(self, self.doc_editor)
        self.source_reload.start()

        geometry = get_monitor_geometry()
        if geometry:
            self.set_default_size(
                int(geometry.width * 0.8), int(geometry.height * 0.8)
            )
        else:
            self.set_default_size(1100, 800)

        # HeaderBar with left-aligned menu and centered title
        self.header_bar = Adw.HeaderBar()
        vbox.append(self.header_bar)

        # Create the menu model and the popover menubar
        self.menu_model = MainMenu()
        self.menubar = Gtk.PopoverMenuBar.new_from_model(self.menu_model)
        self.menubar.add_css_class("in-header-menubar")
        self.header_bar.pack_start(self.menubar)

        # Persistent banner shown while the active machine is still the
        # untouched placeholder created on first launch.
        self.setup_banner = Adw.Banner()
        self.setup_banner.set_title(_("Set up your machine to get started"))
        self.setup_banner.set_button_label(_("Set Up Machine"))
        self.setup_banner.connect(
            "button-clicked", self._on_setup_banner_clicked
        )
        vbox.append(self.setup_banner)

        # Set up Recent Files manager
        self.recent_manager = Gtk.RecentManager.get_default()
        self._recent_manager_handler_id = self.recent_manager.connect(
            "changed", self.project_cmd.update_recent_files_menu
        )
        self.connect("unrealize", self._on_unrealize)
        self.project_cmd.update_recent_files_menu()

        # Create and set the centered title widget
        window_title = Adw.WindowTitle(
            title=self.get_title() or "", subtitle=__version__ or ""
        )
        self.header_bar.set_title_widget(window_title)

        # Add machine selector to the header bar (right side)
        self.machine_selector = MachineDropdown()
        self.header_bar.pack_end(self.machine_selector)

        # A horizontal paned holds the document sidebar and the main area.
        # The sidebar spans the full height of the window, so the bottom
        # panel only occupies the area next to it.
        self.content_paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL)
        self.content_paned.set_resize_start_child(False)
        self.content_paned.set_resize_end_child(True)
        self.content_paned.set_shrink_start_child(False)
        self.content_paned.set_shrink_end_child(False)
        self.sidebar = Sidebar(self.doc_editor)
        self.content_paned.set_start_child(self.sidebar)
        self._sidebar_width_timeout_id: int | None = None
        self.content_paned.connect(
            "notify::position", self._on_sidebar_position_changed
        )
        self.connect("unmap", self._on_sidebar_unmapped)

        self._status_overlay = Gtk.Overlay()
        self._status_overlay.set_child(self.content_paned)

        self._status_message_label = Gtk.Label(
            halign=Gtk.Align.END,
            valign=Gtk.Align.END,
            margin_end=12,
            margin_bottom=6,
        )
        self._status_message_label.add_css_class("status-message-overlay")
        self._status_message_label.set_visible(False)
        self._status_overlay.add_overlay(self._status_message_label)

        vbox.append(self._status_overlay)

        # Create a vertical paned for the main content and the bottom
        # control panel. It is the end child of the horizontal paned.
        self.vertical_paned = Gtk.Paned(orientation=Gtk.Orientation.VERTICAL)
        self.vertical_paned.set_resize_start_child(True)
        self.vertical_paned.set_resize_end_child(False)
        self.vertical_paned.set_shrink_start_child(False)
        self.vertical_paned.set_shrink_end_child(False)
        self.content_paned.set_end_child(self.vertical_paned)

        # Create a stack for switching between main view and addon pages
        self.main_stack = Gtk.Stack()
        self.main_stack.set_vexpand(True)
        self.main_stack.set_transition_type(
            Gtk.StackTransitionType.SLIDE_UP_DOWN
        )
        self.vertical_paned.set_start_child(self.main_stack)

        # Create a container for the main UI
        main_ui_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.main_stack.add_named(main_ui_box, "main")

        # Create and add the main toolbar.
        self.toolbar = MainToolbar()
        self._connect_toolbar_signals()
        main_ui_box.append(self.toolbar)

        # Create an overlay so the right panel can float above the canvas.
        self._canvas_overlay = Gtk.Overlay()
        self._canvas_overlay.set_vexpand(True)
        main_ui_box.append(self._canvas_overlay)

        # Apply styles
        apply_css(css)

        # Determine initial machine dimensions for canvases.
        context = get_context()
        config = context.config
        if config.machine:
            viewport = ViewportConfig.from_machine(config.machine)
        else:
            viewport = ViewportConfig.default()

        self.surface = WorkSurface(
            editor=self.doc_editor,
            parent_window=self,
            machine=config.machine,
            cam_visible=True,  # Will be set by action state
        )
        self.surface.set_hexpand(True)

        # Initialize drag-and-drop command for the surface
        self.drag_drop_cmd = DragDropCmd(self, self.surface)
        self.surface.drag_drop_cmd = self.drag_drop_cmd
        self.drag_drop_cmd.setup_drop_targets()

        # Set up action registry before registering actions
        action_registry.set_window(self)
        self.action_registry = action_registry

        # Let addons register action extension handlers before
        # ActionManager.register_actions() invokes setup handlers.
        call_registration_hooks(context.plugin_mgr, window_required=True)

        # Setup keyboard actions using the new ActionManager.
        self.action_manager = ActionManager(self)
        self.action_manager.register_actions()

        shortcut_controller = Gtk.ShortcutController()
        self.action_manager.register_shortcuts(shortcut_controller)
        self.add_controller(shortcut_controller)

        # Connect document signals
        doc = self.doc_editor.doc
        self._old_doc = doc  # Track initial document for signal reconnection
        self._initialize_document()
        doc.updated.connect(self.on_doc_changed)
        doc.descendant_added.connect(self.on_doc_changed)
        doc.descendant_removed.connect(self.on_doc_changed)
        doc.descendant_updated.connect(self.on_doc_changed)
        doc.descendant_transform_changed.connect(
            self._on_doc_transform_changed
        )
        doc.history_manager.changed.connect(self.on_history_changed)

        # Connect editor signals
        self.doc_editor.notification_requested.connect(
            self._on_editor_notification
        )
        self.doc_editor.saved_state_changed.connect(
            self.project_cmd.on_saved_state_changed
        )
        self.doc_editor.document_changed.connect(self._on_document_changed)

        # Create the view stack for 2D and 3D views
        self.view_stack = Gtk.Stack()
        self.view_stack.set_transition_type(
            Gtk.StackTransitionType.SLIDE_LEFT_RIGHT
        )
        self.view_stack.set_margin_start(12)
        self.view_stack.set_hexpand(True)

        # The view stack is the base child of the canvas overlay
        self._canvas_overlay.set_child(self.view_stack)

        # Wrap surface in an overlay to allow preview controls
        self.surface_overlay = Gtk.Overlay()
        self.surface_overlay.set_child(self.surface)
        self._surface_vis_overlay = VisibilityOverlay(
            show_workpiece=True,
            show_camera=bool(
                config.machine
                and any(c.enabled for c in config.machine.cameras)
            ),
            show_tabs=True,
            show_nogo_zones=bool(config.machine and config.machine.nogo_zones),
            shortcuts=SHORTCUTS,
        )
        # The right pane is created later; the final margin is applied
        # once it exists via _apply_right_panel_visibility.
        self._surface_vis_overlay.set_margin_end(DEFAULT_OVERLAY_MARGIN)
        self.surface_overlay.add_overlay(self._surface_vis_overlay)
        self._time_estimate_overlay = TimeEstimateOverlay()
        self.surface_overlay.add_overlay(self._time_estimate_overlay)
        self.view_stack.add_named(self.surface_overlay, "2d")

        # Add a click handler to unfocus when clicking the "dead space" of the
        # canvas area. This is the correct place for this handler, as it won't
        # interfere with clicks on the sidebar.
        canvas_click_gesture = Gtk.GestureClick.new()
        canvas_click_gesture.connect(
            "pressed", self._on_canvas_area_click_pressed
        )
        # self.surface_overlay.add_controller(canvas_click_gesture)

        if canvas3d_initialized:
            self._create_canvas3d(context, viewport)

        self._sync_view_toggle_actions()

        # Undo/Redo buttons are now connected to the doc via actions.
        self.toolbar.undo_button.set_history_manager(
            self.doc_editor.history_manager
        )
        self.toolbar.redo_button.set_history_manager(
            self.doc_editor.history_manager
        )

        # Create a vertical paned for the right pane content
        self._right_pane = Gtk.ScrolledWindow()
        self._right_pane.set_policy(
            Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC
        )
        self._right_pane.set_vexpand(True)
        self._right_pane.add_css_class("right-panel-overlay")
        self._right_pane.set_halign(Gtk.Align.END)
        self._right_pane.set_valign(Gtk.Align.START)
        self._right_pane.set_propagate_natural_height(True)
        self._canvas_overlay.add_overlay(self._right_pane)

        # Create a vertical box to organize the content within the
        # ScrolledWindow.
        right_pane_box = CappedWidthBox(
            430, orientation=Gtk.Orientation.VERTICAL
        )
        right_pane_box.set_size_request(430, -1)
        self._right_pane.set_child(right_pane_box)

        # Register built-in property providers before creating the widget
        register_builtin_providers()

        # Add the WorkpiecePropertiesWidget
        self.item_props_widget = DocItemPropertiesWidget(
            editor=self.doc_editor
        )
        self.item_props_widget.workflow_settings_requested.connect(
            self._on_workflow_settings_requested
        )
        item_props_container = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.item_props_widget.set_margin_top(6)
        self.item_props_widget.set_margin_end(12)
        item_props_container.append(self.item_props_widget)

        self.item_revealer = Gtk.Revealer()
        self.item_revealer.set_child(item_props_container)
        self.item_revealer.set_reveal_child(False)
        self.item_revealer.set_transition_type(
            Gtk.RevealerTransitionType.SLIDE_UP
        )
        right_pane_box.append(self.item_revealer)

        self.sidebar.item_selected.connect(self._on_sidebar_item_selected)
        self.sidebar.item_hovered.connect(self._on_sidebar_item_hovered)
        self.sidebar.import_requested.connect(self.on_menu_import)
        self.sidebar.set_doc(self.doc_editor.doc)
        self.sidebar.set_visible(get_context().config.sidebar_visible)
        GLib.idle_add(self._restore_sidebar_width)

        # Connect signals for item selection and actions
        self.surface.selection_changed.connect(self._on_selection_changed)
        self.surface.elements_deleted.connect(self.on_elements_deleted)
        self.surface.cut_requested.connect(self.on_cut_requested)
        self.surface.copy_requested.connect(self.on_copy_requested)
        self.surface.paste_requested.connect(self.on_paste_requested)
        self.surface.duplicate_requested.connect(self.on_duplicate_requested)
        self.surface.transform_initiated.connect(
            self._on_surface_transform_initiated
        )
        self.surface.transform_end.connect(self._on_surface_transform_end)
        self.surface.work_zero_requested.connect(self._on_work_zero_requested)
        self.surface.click_to_zero_cancelled.connect(
            self._on_click_to_zero_cancelled
        )
        self.surface.move_head_requested.connect(self._on_move_head_requested)
        self.surface.move_head_cancelled.connect(self._on_move_head_cancelled)

        # Connect new signal from WorkSurface for edit item requests
        self.surface.edit_item_requested.connect(self._on_edit_item_requested)

        # Create the control panel
        config = get_context().config
        self.bottom_panel = BottomPanel(
            config.machine, self.doc_editor, self.machine_cmd
        )
        self.bottom_panel.set_size_request(-1, self._last_bottom_panel_height)
        self.bottom_panel.set_visible(True)
        self.vertical_paned.set_end_child(self.bottom_panel)

        self.bottom_panel.gcode_viewer.line_activated.connect(
            self._on_gcode_line_activated
        )

        config = get_context().config
        if config.bottom_panel:
            self.bottom_panel.from_dict(config.bottom_panel)

        self.bottom_panel.tab_changed.connect(self._on_bottom_tab_changed)
        self.bottom_panel.layout_changed.connect(
            self._on_bottom_layout_changed
        )

        self.bottom_panel.click_to_zero_mode_changed.connect(
            self._on_click_to_zero_mode_changed
        )
        self.bottom_panel.move_to_mode_changed.connect(
            self._on_move_to_mode_changed
        )

        self.bottom_panel.asset_browser.add_asset_requested.connect(
            self.on_add_asset_requested
        )
        self.bottom_panel.asset_browser.asset_activated.connect(
            self.on_asset_activated
        )

        self.bottom_panel.set_get_bounds_callback(
            self.surface.get_selection_bounds
        )

        self.doc_editor.document_settled.connect(self._on_document_settled)

        self.view_stack.connect(
            "notify::visible-child-name", self._on_view_stack_changed
        )

        # Connect to position signal to remember user's chosen height
        self.vertical_paned.connect(
            "notify::position", self._on_vertical_pane_position_changed
        )

        # Create and add the progress bar at the bottom of vbox
        self.progress_bar = ProgressBar(task_mgr)
        gesture = Gtk.GestureClick()
        gesture.connect(
            "pressed", lambda *args: self.on_status_bar_clicked(None)
        )
        self.progress_bar.add_controller(gesture)
        vbox.append(self.progress_bar)

        self.doc_editor.pipeline.job_time_updated.connect(
            self._on_job_time_updated
        )
        self.doc_editor.pipeline.job_generation_finished.connect(
            self._on_job_generation_finished_for_preview
        )

        # Set up config signals.
        config.changed.connect(self.on_config_changed)
        # The machine menu lists every configured machine, so rebuild it
        # whenever the set of machines or their names change.
        context.machine_mgr.machine_added.connect(self._update_machines_menu)
        context.machine_mgr.machine_removed.connect(self._update_machines_menu)
        context.machine_mgr.machine_updated.connect(self._update_machines_menu)
        task_mgr.tasks_updated.connect(self.on_running_tasks_changed)
        self.needs_homing = (
            config.machine.home_on_start if config.machine else False
        )

        # Set initial state
        self.on_config_changed(None)

        # Apply saved visibility state
        self._apply_saved_visibility_state()

        # Notify addons that main window is ready
        context.plugin_mgr.hook.main_window_ready(main_window=self)

        # Activation follows window-ready so a setup callback can present
        # a dialog. It runs for addons enabled at startup; an addon
        # enabled later is activated by the Addon Manager.
        self._activate_startup_addons()

        # Trigger startup tasks when window is shown
        self.connect("map", self._trigger_startup_tasks)

    def _activate_startup_addons(self) -> None:
        """Runs the activation callback of every enabled addon."""
        addon_mgr = get_context().addon_mgr
        for addon_name in list(addon_mgr.loaded_addons):
            addon_mgr.activate_addon(addon_name, ActivationReason.STARTUP)

    def _trigger_startup_tasks(self, widget):
        """
        Runs once when the window is first shown.
        """
        # Disconnect self to ensure it only runs once
        self.disconnect_by_func(self._trigger_startup_tasks)

        # Initialize usage tracking based on saved consent
        config = get_context().config
        consent_pending = not (
            config.has_consented_tracking or config.has_declined_tracking
        )
        if config.has_consented_tracking:
            self._start_usage_tracking()
        elif config.has_declined_tracking:
            pass  # Explicitly do nothing, respecting the user's choice
        else:
            dialog = UsageConsentDialog()
            dialog.present(self)
            # Avoid piling windows: open the first-run wizard only
            # after the consent dialog has been answered.
            dialog.connect("response", self._on_consent_responded)

        # Trigger the non-blocking check for addon updates
        self.update_cmd.check_for_updates_on_startup()

        # Trigger the non-blocking check for app version updates
        self.app_update_checker.check_on_startup()

        # On first launch, offer the machine setup wizard instead of
        # silently keeping the auto-created placeholder machine. While
        # the consent dialog is up, it chains the presentation so the
        # two don't stack up. The profile-review dialogs likewise run
        # only after both are done, since presenting several modal
        # dialogs at once leaves one invisible but focus-grabbing on
        # some window managers.
        if consent_pending:
            return
        GLib.idle_add(self._maybe_present_first_run_wizard)

    def _start_usage_tracking(self):
        """Starts reporting the current session and configured machines.
        Called both on startup with saved consent and immediately after
        the user accepts the consent dialog."""
        tracker = get_usage_tracker()
        tracker.set_enabled(True)
        tracker.track_page_view("/view/2d", "2D View")
        tracker.track_machines(get_context().machine_mgr.get_machines())

    def _on_consent_responded(self, dialog, response_id):
        if response_id == "accept":
            self._start_usage_tracking()
        GLib.idle_add(self._maybe_present_first_run_wizard)

    def _maybe_present_first_run_wizard(self) -> bool:
        """
        Presents the setup wizard once if no real machine has ever been
        set up (only untouched placeholder machines exist).
        """
        context = get_context()
        config = context.config
        machines = list(context.machine_mgr.machines.values())
        if config.setup_completed:
            self._check_profile_updates()
            return GLib.SOURCE_REMOVE
        if not all(machine.placeholder for machine in machines):
            self._check_profile_updates()
            return GLib.SOURCE_REMOVE
        logger.info("First launch detected; presenting setup wizard.")
        self.present_setup_wizard()
        return GLib.SOURCE_REMOVE

    def present_setup_wizard(self):
        """Opens the unified machine setup wizard."""
        if self._setup_wizard is not None:
            self._setup_wizard.present()
            return
        dialog = UnifiedWizard(transient_for=self)
        self._setup_wizard = dialog
        self._setup_wizard_completed = False
        dialog.profile_created.connect(self._on_setup_wizard_profile_created)
        dialog.connect("close-request", self._on_setup_wizard_closed)
        dialog.present()

    def _on_setup_wizard_closed(self, *args) -> bool:
        """Handles the user cancelling the setup wizard.

        Falls back to the placeholder machine and marks setup as
        handled so the wizard is never forced on the user again.
        """
        self._setup_wizard = None
        if self._setup_wizard_completed:
            GLib.idle_add(self._check_profile_updates)
            return False
        self._setup_wizard_completed = True
        get_context().config.set_setup_completed(True)
        logger.info("Setup wizard cancelled; keeping placeholder machine.")
        GLib.idle_add(self._check_profile_updates)
        return False

    def _on_setup_wizard_profile_created(
        self,
        sender,
        *,
        profile,
        machine=None,
    ):
        """Activates the machine created by the wizard.

        The placeholder machine is removed so it does not linger in
        the machine list.
        """
        context = get_context()
        if machine is None:
            machine = profile.create_machine(context)
        self._setup_wizard_completed = True
        self._setup_wizard = None
        context.config.set_setup_completed(True)

        manager = context.machine_mgr
        manager.set_active_machine(machine)
        for placeholder in manager.get_placeholder_machines():
            if placeholder.id != machine.id:
                manager.remove_machine(placeholder.id)

    def _on_setup_banner_clicked(self, banner):
        self.present_setup_wizard()

    def _update_setup_banner(self):
        """Shows the banner only while a placeholder machine is active."""
        config = get_context().config
        show_banner = bool(config.machine and config.machine.placeholder)
        self.setup_banner.set_revealed(show_banner)

    def _check_profile_updates(self) -> bool:
        """
        Presents the profile-review dialog for machines whose source
        device profile changed since their last review, then the
        schema-review dialog for machines saved by an older app
        version that are missing new settings.

        The schema check runs *after* the profile reviews so that
        profile-provided values are written first — the schema
        migration then only surfaces settings the profile did not
        cover.
        """
        context = get_context()
        reviewable = context.machine_mgr.get_pending_profile_reviews()
        if reviewable:
            self._present_profile_reviews(
                reviewable,
                on_done=self._check_schema_migrations,
            )
            return GLib.SOURCE_REMOVE

        # No profile reviews pending — go straight to schema migrations.
        GLib.idle_add(self._check_schema_migrations)
        return GLib.SOURCE_REMOVE

    def _check_schema_migrations(self) -> bool:
        """Presents the schema-review dialog for machines saved by an
        older app version that are missing new head/machine settings.
        """
        context = get_context()
        pending = context.machine_mgr.get_pending_schema_migrations()
        if pending:
            self._present_schema_reviews(pending)
        return GLib.SOURCE_REMOVE

    def _present_schema_reviews(self, queue):
        """Shows schema-review dialogs sequentially for outdated
        machines."""
        if not queue:
            return
        machine, diffs = queue[0]
        dialog = SchemaReviewDialog(
            machine,
            diffs,
            transient_for=self,
            on_closed=lambda: self._present_schema_reviews(queue[1:]),
        )
        dialog.present()

    def _present_profile_reviews(self, queue, on_done=None):
        """Shows review dialogs sequentially for outdated machines.

        ``on_done`` is called after the last dialog closes so the
        caller can chain a follow-up (e.g. the schema-migration
        check).
        """
        if not queue:
            if on_done is not None:
                GLib.idle_add(on_done)
            return
        machine, profile = queue[0]
        dialog = ProfileReviewDialog(
            machine,
            profile,
            transient_for=self,
            on_closed=lambda: self._present_profile_reviews(
                queue[1:], on_done=on_done
            ),
        )
        dialog.present()

    def _on_click_to_zero_mode_changed(self, sender, *, active: bool):
        """Handle click-to-zero mode toggle from control panel."""
        self.surface.set_click_to_zero_mode(active)

    def _on_work_zero_requested(self, sender, *, x: float, y: float):
        """Handle work zero request from canvas click."""
        config = get_context().config
        machine = config.machine
        if not machine:
            return

        async def set_zero_func(ctx):
            if machine:
                await machine.set_work_origin(
                    round(x, machine.gcode_precision),
                    round(y, machine.gcode_precision),
                    0.0,
                )

        task_mgr.add_coroutine(set_zero_func)
        self.bottom_panel.set_click_to_zero_mode(False)

    def _on_click_to_zero_cancelled(self, sender):
        """Handle click-to-zero mode cancellation."""
        self.bottom_panel.set_click_to_zero_mode(False)

    def _on_move_to_mode_changed(self, sender, *, active: bool):
        """Handle click-to-move-head mode toggle from control panel."""
        self.surface.set_move_head_mode(active)

    def _on_move_head_requested(self, sender, *, x: float, y: float):
        """Move the laser head to the clicked canvas position."""
        config = get_context().config
        machine = config.machine
        if not machine:
            return

        pointer_offset = (
            machine.get_pointer_offset()
            if machine.pointer_alignment_enabled
            else (0.0, 0.0)
        )
        x_off, y_off, _ = machine.panel.get_command_offset(
            wcs_offset=machine.get_active_wcs_offset(),
            wcs_is_workarea_origin=machine.wcs_origin_is_workarea_origin,
            extra_offset=pointer_offset,
        )
        self.machine_cmd.move_to(
            machine,
            round(x - x_off, machine.gcode_precision),
            round(y - y_off, machine.gcode_precision),
            speed=self.bottom_panel.jog_speed,
        )
        self.bottom_panel.set_move_to_mode(False)

    def _on_move_head_cancelled(self, sender):
        """Handle click-to-move-head mode cancellation."""
        self.bottom_panel.set_move_to_mode(False)

    def _apply_saved_visibility_state(self):
        """
        Applies the saved visibility state for control panel.
        This should be called after actions are registered.
        """
        config = get_context().config

        bottom_panel_action = self.action_manager.get_action(
            "toggle_bottom_panel"
        )
        if (
            bottom_panel_action
            and config.bottom_panel
            and config.bottom_panel.get("visible")
        ):
            bottom_panel_action.change_state(GLib.Variant.new_boolean(True))

        self._apply_right_panel_visibility()

    def add_stack_page(self, name: str, widget: Gtk.Widget):
        """Add a page to the main stack.

        This is a public API for addons to add their own pages to the
        main stack (e.g., editor views).

        Args:
            name: The name/identifier for the page
            widget: The widget to add as a page
        """
        self.main_stack.add_named(widget, name)

    def show_stack_page(self, name: str):
        """Switch to a named page in the main stack.

        Args:
            name: The name of the page to show
        """
        self.main_stack.set_visible_child_name(name)

    def remove_stack_page(self, name: str):
        """Remove a page from the main stack.

        Args:
            name: The name of the page to remove
        """
        child = self.main_stack.get_child_by_name(name)
        if child:
            self.main_stack.remove(child)

    def get_stack_page(self, name: str) -> Gtk.Widget | None:
        """Get a page widget from the main stack by name.

        Args:
            name: The name of the page to get

        Returns:
            The widget if found, None otherwise
        """
        return self.main_stack.get_child_by_name(name)

    def open_modal_page(self, name: str):
        """Open a modal page, hiding auxiliary panels.

        This is used for full-screen editor modes (like the sketcher) that
        should hide panels like the control panel.

        Args:
            name: The name of the modal page to show
        """
        self._saved_bottom_panel_visible = self.bottom_panel.get_visible()
        if self._saved_bottom_panel_visible:
            self.bottom_panel.set_visible(False)
        self._saved_sidebar_visible = self.sidebar.get_visible()
        if self._saved_sidebar_visible:
            self.sidebar.set_visible(False)
        self.main_stack.set_visible_child_name(name)

    def close_modal_page(self):
        """Close the current modal page and return to main view.

        Restores the visibility of auxiliary panels that were hidden.
        """
        if self._saved_bottom_panel_visible:
            self.bottom_panel.set_visible(True)
        if self._saved_sidebar_visible:
            self.sidebar.set_visible(True)
            GLib.idle_add(self._restore_sidebar_width)
        self.main_stack.set_visible_child_name("main")

    def on_add_child(self, sender):
        """Handler for adding a new stock item."""
        self.doc_editor.stock.add_stock()

    def on_add_asset_requested(self, sender, *, type_name: str):
        """Handler for add asset requests, dispatches via action lookup."""
        asset_cls = asset_type_registry.get(type_name)
        if asset_cls and asset_cls.add_action:
            action = self.action_manager.get_action(asset_cls.add_action)
            if action:
                action.activate(None)

    def on_asset_activated(self, sender, *, asset):
        """Handler for asset activation, dispatches via action lookup."""
        asset_cls = type(asset)
        if asset_cls.activate_action:
            action = self.action_manager.get_action(asset_cls.activate_action)
            if action:
                action.activate(GLib.Variant.new_string(asset.uid))

    def _on_edit_item_requested(self, sender, *, item, action_name: str):
        """Signal handler for edit item requests from the surface."""
        action = self.action_manager.get_action(action_name)
        if action:
            action.activate(GLib.Variant.new_string(item.uid))

    def _on_select_items_requested(self, sender, *, items, **kwargs):
        self.surface.select_items(items)

    def load_project(self, file_path: Path):
        """Public method to load a project from a given path."""
        self.project_cmd.load_project(file_path)

    def _update_machines_menu(self, *args, **kwargs):
        """Rebuilds the machine selection menu and syncs its action state."""
        context = get_context()
        machines = context.machine_mgr.get_machines()
        self.menu_model.update_machines_menu(machines)

        active_machine = context.config.machine
        action = self.action_manager.get_action("select-machine")
        action.set_state(
            GLib.Variant.new_string(
                active_machine.id if active_machine else ""
            )
        )

    def _update_macros_menu(self, *args):
        """Rebuilds the dynamic 'Macros' menu."""
        config = get_context().config
        if not config.machine:
            self.menu_model.update_macros_menu([])
            return

        macros = sorted(
            config.machine.macros.values(), key=lambda m: m.name.lower()
        )
        enabled_macros = [m for m in macros if m.enabled]
        self.menu_model.update_macros_menu(enabled_macros)

    def on_execute_macro(self, action: Gio.SimpleAction, param: GLib.Variant):
        """Handler for the 'execute-macro' action."""
        config = get_context().config
        if not config.machine:
            return
        macro_uid = param.get_string()
        logger.info(f"Executing macro: {macro_uid}")
        self.machine_cmd.execute_macro_by_uid(config.machine, macro_uid)

    def _on_job_started(self, sender):
        logger.debug("Job started")
        self.machine_selector.update_eta(None)
        machine = get_context().config.machine
        if machine is not None and machine.requires_manual_start:
            # The device reports no state while it receives the job,
            # and the transfer is over before anything moves, so say
            # what is happening in the status line.
            self.machine_selector.update_activity(
                _("Transferring job…"), machine
            )
        self._start_eta_timer()
        self._update_actions_and_ui()

    def _on_addon_state_changed(self, sender, addon_name):
        """Handle addon enable/disable to refresh action handlers."""
        if addon_name in sender.loaded_addons:
            call_registration_hooks(
                get_context().plugin_mgr, window_required=True
            )
        action_extension_registry.invoke_setup_handlers(self.action_manager)
        self.action_manager.update_action_states()

    def _on_job_progress_updated(self, metrics: dict):
        """Callback for when job progress is updated."""
        eta_seconds = metrics.get("eta_seconds")
        self.machine_selector.update_eta(eta_seconds)

    def _start_eta_timer(self):
        """
        Runs a one-per-second refresh of the ETA while a job runs.

        The progress signal is push-only: drivers that acknowledge
        buffered commands deliver all their updates within the first
        moments of a job, after which nothing would ever redraw the
        countdown.
        """
        self._stop_eta_timer()
        self._eta_timeout_id = GLib.timeout_add(
            self.ETA_UPDATE_INTERVAL_MS, self._on_eta_timer_tick
        )

    def _stop_eta_timer(self):
        if self._eta_timeout_id is not None:
            GLib.source_remove(self._eta_timeout_id)
            self._eta_timeout_id = None

    def _on_eta_timer_tick(self):
        monitor = self.machine_cmd.current_monitor
        if monitor is None:
            self._eta_timeout_id = None
            return GLib.SOURCE_REMOVE
        self.machine_selector.update_eta(monitor.metrics.get("eta_seconds"))
        return GLib.SOURCE_CONTINUE

    def _on_job_finished(self, sender):
        """Handles the completion of a machine job."""
        logger.debug("Job finished")
        self._stop_eta_timer()
        self.machine_selector.update_eta(None)
        self.machine_selector.update_activity(None)

    def _on_job_result(self, sender, *, kind, outcome, machine=None):
        """Reports how a finished job ended to the user.

        A controller that only accepts a file gives no sign of its own
        that the upload is through, so the end of the transfer and its
        outcome are reported here. Failures are left to ``send_job``,
        which reports them with the underlying error.
        """
        # This is the one completion signal every job path emits, so
        # the transient transfer text is cleared here rather than only
        # from the machine's own job-finished signal, which a
        # file-accepting controller may never send.
        self.machine_selector.update_activity(None)
        if kind is not JobKind.SEND or machine is None:
            return
        if not machine.requires_manual_start:
            return
        if outcome is JobOutcome.COMPLETED:
            message = _(
                "Job sent to {machine}. Start it at the control panel."
            ).format(machine=machine.name)
        elif outcome is JobOutcome.CANCELLED:
            message = _("Transfer to {machine} cancelled.").format(
                machine=machine.name
            )
        else:
            return
        self._on_editor_notification(self, message)

    def _on_job_future_done(self, future: Future):
        """Callback for when the job submission task completes or fails."""
        try:
            # Check for exceptions during job assembly or submission.
            future.result()
        except Exception:
            logger.exception("Job submission failed")
            # If the submission failed, the driver's 'job_finished' signal
            # will never fire, so we must stop the live view here to prevent
            # the UI from getting stuck.
            self._stop_eta_timer()
            self.machine_selector.update_eta(None)
            self.machine_selector.update_activity(None)

        # Ensure UI is updated (e.g. Cancel button disabled, others enabled)
        self._update_actions_and_ui()

    def _on_bottom_tab_changed(self, sender, *, name: str):
        if name == "gcode":
            self.refresh_previews()
        self._save_bottom_panel()

    def _on_bottom_layout_changed(self, sender):
        self._save_bottom_panel()

    def _save_bottom_panel(self):
        get_context().config.set_bottom_panel(self.bottom_panel.to_dict())

    def _on_gcode_line_activated(self, sender, *, line_number: int):
        """
        Handles the user activating a line in the G-code previewer.
        Syncs the highlight and the 3D playback slider.
        """
        # 1. Update the visual highlight to match the cursor, no scroll.
        self.bottom_panel.gcode_viewer.highlight_line(
            line_number, use_align=False
        )

        # 2. If 3D playback is active, sync the slider.
        op_map = self.bottom_panel.gcode_viewer.op_map
        op_index = op_map.op_for_line(line_number) if op_map else None
        if op_index is not None:
            self._is_syncing_3d = True
            self._canvas3d_playback.set_playback_position(op_index)
            if self.canvas3d:
                self.canvas3d.queue_render()
            self._is_syncing_3d = False

    def _on_3d_playback_step_changed(self, sender, *, ops_index: int):
        """
        Handles the 3D playback slider changing. Syncs the G-code viewer
        highlight to the corresponding line.
        """
        if self._is_syncing_3d:
            return
        self.bottom_panel.gcode_viewer.highlight_op(ops_index)

    def _on_vertical_pane_position_changed(self, paned, param):
        position = paned.get_position()
        full_height = paned.get_height()
        panel_height = full_height - position
        if panel_height > 1:
            self._last_bottom_panel_height = panel_height

    def _on_surface_transform_initiated(self, sender):
        pass

    def _on_view_stack_changed(self, stack: Gtk.Stack, param):
        """Handles logic when switching between 2D and 3D views."""
        child_name = stack.get_visible_child_name()
        if child_name == "3d":
            self._update_3d_view_content()
        self._update_actions_and_ui()

    def _update_3d_view_content(self):
        """
        Updates the 3D canvas by delegating to its internal update method.
        This is now a fast, non-blocking operation.
        """
        if not self.canvas3d:
            return
        if self.canvas3d.has_stale_job():
            self.refresh_previews()
        self.canvas3d.update_scene_from_doc()

    def _update_gcode_preview(
        self, gcode_string: str | None, op_map: MachineCodeOpMap | None
    ):
        """Updates the G-code preview panel from a pre-generated string."""
        if gcode_string is None:
            self.bottom_panel.gcode_viewer.clear()
            self._canvas3d_playback.set_op_map(None)
            return

        self.bottom_panel.gcode_viewer.set_gcode(gcode_string)
        self._canvas3d_playback.set_op_map(op_map)
        if op_map:
            self.bottom_panel.gcode_viewer.set_op_map(op_map)

    def on_show_3d_view(
        self, action: Gio.SimpleAction, value: GLib.Variant | None
    ):
        """Delegates the view switching logic to the command module."""
        self.view_cmd.toggle_3d_view(action, value)

    def on_toggle_camera_view_state_change(
        self, action: Gio.SimpleAction, value: GLib.Variant
    ):
        is_visible = value.get_boolean()
        self.surface.set_camera_image_visibility(is_visible)
        action.set_state(value)
        config = get_context().config
        config.canvas_view.show_camera = is_visible
        config.changed.send(config)

    def on_toggle_travel_view_state_change(
        self, action: Gio.SimpleAction, value: GLib.Variant
    ):
        is_visible = value.get_boolean()
        self.surface.set_show_travel_moves(is_visible)
        if self.canvas3d is not None:
            self.canvas3d.set_show_travel_moves(is_visible)
        action.set_state(value)
        config = get_context().config
        config.canvas_view.show_travel_lines = is_visible
        config.changed.send(config)

    def on_show_nogo_zones_state_change(
        self, action: Gio.SimpleAction, value: GLib.Variant
    ):
        is_visible = value.get_boolean()
        self.surface.set_show_nogo_zones(is_visible)
        if self.canvas3d is not None:
            self.canvas3d.set_show_nogo_zones(is_visible)
        action.set_state(value)
        config = get_context().config
        config.canvas_view.show_nogo_zones = is_visible
        config.changed.send(config)

    def on_show_models_state_change(
        self, action: Gio.SimpleAction, value: GLib.Variant
    ):
        is_visible = value.get_boolean()
        if self.canvas3d is not None:
            self.canvas3d.set_show_models(is_visible)
        action.set_state(value)
        config = get_context().config
        config.canvas_view.show_models = is_visible
        config.changed.send(config)

    def on_show_grid_state_change(
        self, action: Gio.SimpleAction, value: GLib.Variant
    ):
        is_visible = value.get_boolean()
        if self.canvas3d is not None:
            self.canvas3d.set_show_grid(is_visible)
        action.set_state(value)
        config = get_context().config
        config.canvas_view.show_grid = is_visible
        config.changed.send(config)

    def on_show_workpieces_state_change(
        self, action: Gio.SimpleAction, value: GLib.Variant
    ):
        is_visible = value.get_boolean()
        self.surface.set_workpieces_visible(is_visible)
        action.set_state(value)
        config = get_context().config
        config.canvas_view.show_workpieces = is_visible
        config.changed.send(config)

    def on_show_workpiece_image_state_change(
        self, action: Gio.SimpleAction, value: GLib.Variant
    ):
        is_visible = value.get_boolean()
        if self.canvas3d is not None:
            self.canvas3d.set_show_workpiece_image(is_visible)
        action.set_state(value)
        config = get_context().config
        config.canvas_view.show_workpiece_image = is_visible
        config.changed.send(config)

    def on_view_top(self, action, param):
        """Action handler to set the 3D view to top-down."""
        self.view_cmd.set_view(ViewDirection.TOP, self.canvas3d)

    def on_view_front(self, action, param):
        """Action handler to set the 3D view to front."""
        self.view_cmd.set_view(ViewDirection.FRONT, self.canvas3d)

    def on_view_right(self, action, param):
        """Action handler to set the 3D view to right."""
        self.view_cmd.set_view(ViewDirection.RIGHT, self.canvas3d)

    def on_view_left(self, action, param):
        """Action handler to set the 3D view to left."""
        self.view_cmd.set_view(ViewDirection.LEFT, self.canvas3d)

    def on_view_back(self, action, param):
        """Action handler to set the 3D view to back."""
        self.view_cmd.set_view(ViewDirection.BACK, self.canvas3d)

    def on_view_iso(self, action, param):
        """Action handler to set the 3D view to isometric."""
        self.view_cmd.set_view(ViewDirection.ISO, self.canvas3d)

    def on_view_perspective_state_change(
        self, action: Gio.SimpleAction, value: GLib.Variant
    ):
        """Handles state changes for the perspective view action."""
        self.view_cmd.toggle_perspective(self.canvas3d, action, value)

    def _initialize_document(self):
        """
        Adds required initial state to a new document, such as default
        steps to the layers' workflows.
        """
        self.doc_editor.step.initialize_default_steps()

    def _sync_view_toggle_actions(self):
        """
        Re-triggers each persisted view toggle action so that both the
        canvas surfaces and the overlay buttons reflect the persisted
        config values at startup.
        """
        am = self.action_manager
        cv = get_context().config.canvas_view

        am.get_action("toggle_camera_view").set_state(
            GLib.Variant.new_boolean(not cv.show_camera)
        )
        self.on_toggle_camera_view_state_change(
            am.get_action("toggle_camera_view"),
            GLib.Variant.new_boolean(cv.show_camera),
        )

        am.get_action("toggle_travel_view").set_state(
            GLib.Variant.new_boolean(not cv.show_travel_lines)
        )
        self.on_toggle_travel_view_state_change(
            am.get_action("toggle_travel_view"),
            GLib.Variant.new_boolean(cv.show_travel_lines),
        )

        am.get_action("show_nogo_zones").set_state(
            GLib.Variant.new_boolean(not cv.show_nogo_zones)
        )
        self.on_show_nogo_zones_state_change(
            am.get_action("show_nogo_zones"),
            GLib.Variant.new_boolean(cv.show_nogo_zones),
        )

        am.get_action("show_models").set_state(
            GLib.Variant.new_boolean(not cv.show_models)
        )
        self.on_show_models_state_change(
            am.get_action("show_models"),
            GLib.Variant.new_boolean(cv.show_models),
        )

        am.get_action("show_grid").set_state(
            GLib.Variant.new_boolean(not cv.show_grid)
        )
        self.on_show_grid_state_change(
            am.get_action("show_grid"),
            GLib.Variant.new_boolean(cv.show_grid),
        )

        am.get_action("show_workpieces").set_state(
            GLib.Variant.new_boolean(not cv.show_workpieces)
        )
        self.on_show_workpieces_state_change(
            am.get_action("show_workpieces"),
            GLib.Variant.new_boolean(cv.show_workpieces),
        )

        am.get_action("show_workpiece_image").set_state(
            GLib.Variant.new_boolean(not cv.show_workpiece_image)
        )
        self.on_show_workpiece_image_state_change(
            am.get_action("show_workpiece_image"),
            GLib.Variant.new_boolean(cv.show_workpiece_image),
        )

        am.get_action("show_tabs").set_state(
            GLib.Variant.new_boolean(not cv.show_tabs)
        )
        am.on_show_tabs_state_change(
            am.get_action("show_tabs"),
            GLib.Variant.new_boolean(cv.show_tabs),
        )

        am.get_action("view_toggle_perspective").set_state(
            GLib.Variant.new_boolean(not cv.perspective_mode)
        )
        self.on_view_perspective_state_change(
            am.get_action("view_toggle_perspective"),
            GLib.Variant.new_boolean(cv.perspective_mode),
        )

    def _connect_toolbar_signals(self):
        """Connects signals from the MainToolbar to their handlers.
        Most buttons are connected via Gio.Actions. Only view-state toggles
        and special widgets are connected here.
        """
        self.toolbar.machine_warning_clicked.connect(
            self.on_machine_warning_clicked
        )
        self.machine_selector.machine_selected.connect(
            self.on_machine_selected_by_selector
        )

    def on_zero_here_clicked(self, action, param):
        """Handler for 'zero-here' action."""
        config = get_context().config
        if not config.machine:
            return

        axes_to_zero = config.machine.available_axes

        async def zero_func(ctx):
            # Explicitly check again to satisfy type checker
            if config.machine:
                await config.machine.set_work_origin_here(axes_to_zero)

        # Launch async zeroing
        task_mgr.add_coroutine(zero_func)

    def _on_canvas_area_click_pressed(self, gesture, n_press, x, y):
        """
        Handler for clicks on the canvas overlay area (the 'dead space').
        It unfocuses any other widget and gives focus to the surface for
        keyboard shortcuts.
        """
        logger.debug("Clicked on canvas area dead space, focusing surface.")
        self.surface.grab_focus()

    def on_machine_selected_by_selector(self, sender, *, machine: Machine):
        """
        Handles the 'machine_selected' signal from the MachineSelector widget,
        delegating the logic to the MachineManager.
        """
        context = get_context()
        context.machine_mgr.set_active_machine(machine)

    def on_machine_selected_by_menu(
        self, action: Gio.SimpleAction, param: GLib.Variant | None
    ):
        """Handles the 'select-machine' action from the Machine menu.

        The menu marks the active machine through the action's string
        state. Updating it immediately keeps the checkmark responsive
        while the machine manager performs the actual switch.
        """
        if param is None:
            return
        context = get_context()
        machine = context.machine_mgr.machines.get(param.get_string())
        if machine is None:
            return
        action.set_state(param)
        context.machine_mgr.set_active_machine(machine)

    def _on_machine_status_changed(self, machine: Machine, state: DeviceState):
        """Called when the active machine's state changes."""
        config = get_context().config
        if (
            self.needs_homing
            and config.machine
            and config.machine.driver
            and state.status == DeviceStatus.IDLE
        ):
            self.needs_homing = False
            driver = config.machine.driver
            task_mgr.add_coroutine(lambda ctx: driver.home())
        self._update_actions_and_ui()

    def _on_connection_status_changed(
        self,
        machine: Machine,
        status: TransportStatus,
        message: str | None = None,
    ):
        """Called when the active machine's connection status changes."""
        if (
            status == TransportStatus.CONNECTED
            and machine.clear_alarm_on_connect
            and machine.device_state.status == DeviceStatus.ALARM
        ):
            logger.info(
                "Machine connected in ALARM state. Auto-clearing alarm."
            )
            self.machine_cmd.clear_alarm(machine)
        self._update_actions_and_ui()

    def _on_machine_hours_changed(self, sender, **kwargs):
        """
        Called when machine hours change. Checks for maintenance notifications.
        """
        due_counters = sender.consume_due_notifications()
        for counter in due_counters:
            msg = _(
                "Maintenance Alert: {name} has reached its limit "
                "({curr} / {limit})"
            ).format(
                name=counter.name,
                curr=format_hours_to_hm(counter.value),
                limit=format_hours_to_hm(counter.notify_at),
            )
            self._on_editor_notification(
                self,
                msg,
                persistent=True,
                action_label=_("View Counters"),
                action_callback=lambda: self._open_machine_hours_dialog(),
            )

    def _open_machine_hours_dialog(self):
        """Opens the machine settings dialog on the Maintenance page."""
        self._present_machine_settings_dialog(initial_page="maintenance")

    def on_history_changed(
        self, history_manager: HistoryManager, command: Command
    ):
        self._update_actions_and_ui()
        # After undo/redo, the document state may have changed in ways
        # that require a full UI sync (e.g., workpiece visibility).
        self.on_doc_changed(self.doc_editor.doc)
        self._update_macros_menu()

    def _on_workflow_settings_requested(self, sender, workflow: Workflow):
        self.sidebar.open_workflow_settings(workflow)

    def on_doc_changed(self, sender, **kwargs):
        # Synchronize UI elements that depend on the document model
        self.surface.update_from_doc()

        # Sync the selectability of stock items based on visibility
        self._sync_element_selectability()

        # Update button sensitivity and other state
        self._update_actions_and_ui()
        self._schedule_3d_scene_update()

    def _schedule_3d_scene_update(self):
        """Coalesces 3D scene refreshes triggered by document changes."""
        if not self.canvas3d:
            return
        if self.view_stack.get_visible_child_name() != "3d":
            return
        if self._3d_scene_update_source_id is not None:
            return
        self._3d_scene_update_source_id = GLib.timeout_add(
            50, self._on_3d_scene_update_idle
        )

    def _on_3d_scene_update_idle(self) -> bool:
        self._3d_scene_update_source_id = None
        self._update_3d_view_content()
        return GLib.SOURCE_REMOVE

    def _on_doc_transform_changed(self, sender, **kwargs):
        self._schedule_3d_scene_update()

    def _sync_element_selectability(self):
        """
        Updates the 'selectable' property of StockElements on the canvas
        based on their visibility.
        """
        # Find all StockElement instances currently on the canvas
        for element in self.surface.find_by_type(StockElement):
            # Stock items are only selectable when they are visible
            element.selectable = element.visible

    def _has_right_pane_content(self) -> bool:
        """Returns True if item properties are revealed."""
        return self.item_revealer.get_reveal_child()

    def _is_right_panel_effectively_visible(self) -> bool:
        """
        Returns True if the right panel should be on screen.

        The panel is shown when the user's visibility toggle is on and
        it has content. An empty pane allocates no space at all.
        """
        config = get_context().config
        return config.right_panel_visible and self._has_right_pane_content()

    def _get_vis_overlay_margin_end(self) -> int:
        """
        Returns the end margin for the canvas visibility overlays. When
        the right panel is shown, they shift left to avoid overlapping
        it; otherwise they align with the canvas edge.
        """
        if self._is_right_panel_effectively_visible():
            return RIGHT_PANEL_OVERLAY_MARGIN
        return DEFAULT_OVERLAY_MARGIN

    def _apply_right_panel_visibility(self):
        """
        Shows or hides the right panel and repositions the canvas
        visibility overlays accordingly.
        """
        self._right_pane.set_visible(
            self._is_right_panel_effectively_visible()
        )
        margin_end = self._get_vis_overlay_margin_end()
        if self._surface_vis_overlay is not None:
            self._surface_vis_overlay.set_margin_end(margin_end)
        if self._canvas3d_vis_overlay is not None:
            self._canvas3d_vis_overlay.set_margin_end(margin_end)

    def _on_document_changed(self, sender):
        """
        Handles when a new document is set on the DocEditor.
        Reconnects signal handlers to the new document and updates the UI.
        """
        new_doc = self.doc_editor.doc

        # Disconnect from old document signals if they were connected
        # We need to track the old doc to disconnect properly
        if self._old_doc is not None:
            self._old_doc.updated.disconnect(self.on_doc_changed)
            self._old_doc.descendant_added.disconnect(self.on_doc_changed)
            self._old_doc.descendant_removed.disconnect(self.on_doc_changed)
            self._old_doc.descendant_updated.disconnect(self.on_doc_changed)
            self._old_doc.descendant_transform_changed.disconnect(
                self._on_doc_transform_changed
            )
            self._old_doc.history_manager.changed.disconnect(
                self.on_history_changed
            )

        # Connect to new document's signals
        new_doc.updated.connect(self.on_doc_changed)
        new_doc.descendant_added.connect(self.on_doc_changed)
        new_doc.descendant_removed.connect(self.on_doc_changed)
        new_doc.descendant_updated.connect(self.on_doc_changed)
        new_doc.descendant_transform_changed.connect(
            self._on_doc_transform_changed
        )
        new_doc.history_manager.changed.connect(self.on_history_changed)

        # Store reference to current doc for future disconnection
        self._old_doc = new_doc

        # Update Undo/Redo buttons to listen to the new history manager
        self.toolbar.undo_button.set_history_manager(new_doc.history_manager)
        self.toolbar.redo_button.set_history_manager(new_doc.history_manager)

        # Update child views to point to the new document
        self.bottom_panel.set_doc(new_doc)
        self.sidebar.set_doc(new_doc)

        # Initialize new document
        self._initialize_document()

        GLib.idle_add(self._check_changed_sources)

        # Check for missing step types and image edits and show a dialog
        missing_types = (
            new_doc.missing_step_types | new_doc.missing_image_edit_ops
        )
        if missing_types:
            dialog = MissingFeaturesDialog(self, missing_types)
            dialog.present()

        # Trigger update to sync UI with new document
        self.on_doc_changed(new_doc)

        # Update the UI with the new document's content
        self.on_doc_changed(new_doc)

    def _check_changed_sources(self) -> bool:
        self.source_reload.check_now()
        return GLib.SOURCE_REMOVE

    def _on_editor_notification(
        self,
        sender,
        message: str,
        persistent: bool = False,
        action_label: str | None = None,
        action_callback: Callable | None = None,
    ):
        """
        Shows a toast when requested by the DocEditor.
        If 'persistent' is True, the toast will have a dismiss button and
        remain visible until closed.
        If 'action_label' and 'action_callback' are provided, a button
        will be added to the toast that triggers the callback.
        """
        toast = Adw.Toast.new(message)
        if persistent:
            toast.set_timeout(0)  # 0 = persistent
            toast.set_priority(Adw.ToastPriority.HIGH)

        if action_label and action_callback:
            toast.set_button_label(action_label)
            # Connecting directly to 'button-clicked' is the simplest way
            # to handle a callback without defining a GAction.
            toast.connect("button-clicked", lambda t: action_callback())

        self._add_toast(toast)

    def _add_toast(self, toast: Adw.Toast):
        """Helper to add a toast to the overlay and track it."""
        self._active_toasts.append(toast)
        # Connect to dismissed signal to clean up our reference
        toast.connect("dismissed", self._on_toast_dismissed)
        self.toast_overlay.add_toast(toast)

    def _on_toast_dismissed(self, toast):
        """Removes the toast from the tracking list when dismissed."""
        if toast in self._active_toasts:
            self._active_toasts.remove(toast)

    def _on_surface_transform_end(self, sender, *args, **kwargs):
        """Clears all active toasts from the toast overlay."""
        logger.debug("Clearing all toasts from overlay.")

        # Iterate over a copy of the list because dismiss() triggers removal
        for toast in list(self._active_toasts):
            toast.dismiss()

    def _on_assembly_for_preview_finished(
        self,
        handle: BaseArtifactHandle | None,
        error: Exception | None,
    ):
        """Callback for when the job assembly for previews is complete."""
        if error:
            # Preview assembly is cosmetic and regularly fails for
            # everyday states like an empty document, so it is only
            # logged at debug level.
            logger.debug(
                "Failed to aggregate ops for preview",
                exc_info=error,
            )
            # Release handle on error if it exists
            if handle:
                self.doc_editor.pipeline.artifact_store.release(handle)
            handle = None

        # Schedule the UI update on the main thread, passing the handle.
        # The handle will be released in the main thread callback.
        GLib.idle_add(self._on_previews_ready, handle)

    def _on_previews_ready(self, handle: BaseArtifactHandle | None):
        """
        Main-thread callback to distribute assembled Ops to all consumers.
        This method is responsible for releasing the artifact handle.
        """
        artifact_store = self.doc_editor.pipeline.artifact_store

        with artifact_store.checkout_handle(handle) as final_artifact:
            if final_artifact is None:
                if handle is None:
                    self._update_gcode_preview(None, None)
                    return

                logger.warning("Final artifact is None, not a JobArtifact")
                return

            assert isinstance(final_artifact, JobArtifact)

            # 2. Update G-code Preview
            is_gcode_visible = self.bottom_panel.is_item_visible("gcode")
            is_3d_visible = self.view_stack.get_visible_child_name() == "3d"

            if final_artifact and (is_gcode_visible or is_3d_visible):
                self._update_gcode_preview(
                    final_artifact.machine_code, final_artifact.op_map
                )
            else:
                self._update_gcode_preview(None, None)

        return GLib.SOURCE_REMOVE

    def refresh_previews(self):
        """
        Public method to trigger a refresh of all data previews, like the
        simulator and G-code view.
        """
        if get_context().exit_after_settle:
            return

        is_gcode_visible = self.bottom_panel.is_item_visible("gcode")
        is_3d_visible = self.view_stack.get_visible_child_name() == "3d"

        if not is_gcode_visible and not is_3d_visible:
            return

        config = get_context().config
        if not config.machine:
            # Pass None to clear previews if no machine is configured
            self._on_previews_ready(None)
            return

        # Try to use existing job artifact first
        pipeline = self.doc_editor.pipeline
        if not pipeline.can_generate_job():
            pipeline.invalidate_job_output()
            self._on_previews_ready(None)
            return
        existing_handle = pipeline.get_existing_job_handle()
        if existing_handle is not None:
            # Use existing artifact without regenerating
            self._on_previews_ready(existing_handle)
        else:
            # No existing artifact, trigger generation
            self.doc_editor.file.assemble_job_in_background(
                when_done=self._on_assembly_for_preview_finished
            )

    def _on_job_generation_finished_for_preview(self, sender, **kwargs):
        """Refresh G-code preview after the pipeline finishes a
        rebuild (e.g. triggered by a machine setting change)."""
        if self.bottom_panel.is_item_visible("gcode"):
            self.refresh_previews()

    def _create_canvas3d(self, context, viewport: ViewportConfig):
        """
        Creates a Canvas3D instance and adds it to the view stack.
        """
        self.canvas3d = Canvas3D(
            context,
            self.doc_editor,
            viewport=viewport,
        )
        self._canvas3d_overlay = Gtk.Overlay()
        self._canvas3d_overlay.set_child(self.canvas3d)
        machine = get_context().config.machine
        self._canvas3d_vis_overlay = VisibilityOverlay(
            show_workpiece=False,
            show_models=True,
            show_grid=True,
            show_workpiece_image=True,
            show_nogo_zones=bool(machine and machine.nogo_zones),
            shortcuts=SHORTCUTS,
        )
        # The right pane is created later; the final margin is applied
        # once it exists via _apply_right_panel_visibility.
        self._canvas3d_vis_overlay.set_margin_end(DEFAULT_OVERLAY_MARGIN)
        self._canvas3d_overlay.add_overlay(self._canvas3d_vis_overlay)
        self._canvas3d_playback = PlaybackOverlay()
        self.canvas3d.set_playback_overlay(self._canvas3d_playback)
        self._canvas3d_playback.step_changed.connect(
            self._on_3d_playback_step_changed
        )
        self._canvas3d_time_overlay = TimeEstimateOverlay()
        self._canvas3d_overlay.add_overlay(self._canvas3d_time_overlay)

        # The playback bar lives below the canvas instead of overlapping it,
        # so the canvas area stays unobstructed.
        self._canvas3d_overlay.set_vexpand(True)
        self._canvas3d_page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self._canvas3d_page.append(self._canvas3d_overlay)
        self._canvas3d_page.append(self._canvas3d_playback)
        self.view_stack.add_named(self._canvas3d_page, "3d")

    def _on_document_settled(self, sender):
        """
        Called when all background processing is complete. This is the main
        hook for refreshing previews that depend on the final assembled job.
        """
        self.refresh_previews()
        self._update_actions_and_ui()

    def _on_selection_changed(
        self,
        sender,
        elements: list[CanvasElement],
        active_element: CanvasElement | None,
    ):
        """Handles the 'selection-changed' signal from the WorkSurface."""
        # Get all selected DocItems (WorkPieces, Groups, etc.)
        selected_items = [
            elem.data for elem in elements if isinstance(elem.data, DocItem)
        ]
        selected_uids = {item.uid for item in selected_items}
        if selected_uids == self._canvas_selection_uids:
            return
        if not selected_items and self._canvas_selection_uids:
            # Replacing items (e.g. a calibration test rebuilding
            # itself) briefly clears the selection. Hiding the pane
            # for that moment would drop keyboard focus from its
            # entries and let clicks reach the canvas, so an empty
            # selection is applied one main-loop iteration later,
            # unless new items are selected before that.
            self._canvas_selection_uids = selected_uids
            if not self._empty_selection_source_id:
                self._empty_selection_source_id = GLib.idle_add(
                    self._on_selection_cleared
                )
            return
        self._cancel_selection_cleared()
        self._canvas_selection_uids = selected_uids

        # Get the primary active item from the signal payload
        active_item = (
            active_element.data
            if active_element and isinstance(active_element.data, DocItem)
            else None
        )

        # Reorder the list to put the active one first, if it exists
        if active_item and active_item in selected_items:
            selected_items.remove(active_item)
            selected_items.insert(0, active_item)

        self.item_props_widget.set_items(selected_items)
        self.item_revealer.set_reveal_child(bool(selected_items))
        if selected_items:
            self._sidebar_item = None
        if not self._sidebar_selecting_canvas:
            self.sidebar.set_selected_items(selected_items)
        # Revealing or hiding the item properties changes whether the
        # pane has content and thus whether it allocates space.
        self._apply_right_panel_visibility()
        self.bottom_panel.update_position_menu_sensitivity()
        self._update_actions_and_ui()

    def _on_selection_cleared(self) -> bool:
        self._empty_selection_source_id = 0
        self.item_props_widget.set_items([])
        self.item_revealer.set_reveal_child(False)
        if not self._sidebar_selecting_canvas:
            self.sidebar.set_selected_items([])
        self._apply_right_panel_visibility()
        self.bottom_panel.update_position_menu_sensitivity()
        self._update_actions_and_ui()
        return GLib.SOURCE_REMOVE

    def _cancel_selection_cleared(self):
        if self._empty_selection_source_id:
            GLib.source_remove(self._empty_selection_source_id)
            self._empty_selection_source_id = 0

    def _on_sidebar_item_selected(self, sender, items: list[DocItem]):
        """Shows the sidebar selection on the canvas or in the properties."""
        if not items:
            self._sidebar_item = None
            self.item_props_widget.set_items([])
            self.item_revealer.set_reveal_child(False)
            self.sidebar.set_selected_items([])
            self._apply_right_panel_visibility()
            self._update_actions_and_ui()
            return
        canvas_items = (Group, WorkPiece, StockItem)
        if all(isinstance(item, canvas_items) for item in items):
            self._sidebar_selecting_canvas = True
            try:
                self.surface.select_items(items)
            finally:
                self._sidebar_selecting_canvas = False
            return
        item = items[0]
        self.surface.unselect_all()
        self._sidebar_item = item
        self.item_props_widget.set_items([item])
        self.item_revealer.set_reveal_child(True)
        self.sidebar.set_selected_items([item])
        self._apply_right_panel_visibility()
        self._update_actions_and_ui()

    def _on_sidebar_item_hovered(self, sender, item: DocItem | None):
        """Outlines an item on the canvas while its tree row is hovered."""
        self.surface.set_hovered_item(item)

    def _action_items(self) -> list[DocItem]:
        """Items targeted by rename/remove: canvas, else sidebar."""
        items = list(self.surface.get_selected_items())
        if items:
            return items
        return [self._sidebar_item] if self._sidebar_item is not None else []

    def _restore_sidebar_width(self) -> bool:
        width = get_context().config.sidebar_width
        if width > 0:
            self.content_paned.set_position(width)
        return GLib.SOURCE_REMOVE

    def _on_sidebar_position_changed(self, paned, _pspec):
        if not self.sidebar.get_visible():
            return
        if paned.get_position() <= 0:
            return
        if self._sidebar_width_timeout_id is not None:
            GLib.source_remove(self._sidebar_width_timeout_id)
        self._sidebar_width_timeout_id = GLib.timeout_add(
            400, self._save_sidebar_width
        )

    def _on_sidebar_unmapped(self, _widget):
        if self._sidebar_width_timeout_id is not None:
            GLib.source_remove(self._sidebar_width_timeout_id)
            self._sidebar_width_timeout_id = None

    def _on_unrealize(self, *_args):
        """Releases references held by process-global signal sources."""
        if self._recent_manager_handler_id:
            self.recent_manager.disconnect(self._recent_manager_handler_id)
            self._recent_manager_handler_id = 0
        self.source_reload.stop()

    def destroy(self):
        self._on_unrealize()
        super().destroy()

    def _save_sidebar_width(self) -> bool:
        self._sidebar_width_timeout_id = None
        if self.sidebar.get_visible():
            get_context().config.set_sidebar_width(
                self.content_paned.get_position()
            )
        return GLib.SOURCE_REMOVE

    def on_config_changed(self, sender, **kwargs):
        config = get_context().config
        machine_changed = config.machine is not self._current_machine

        if machine_changed:
            self._on_machine_signals_changed(config)
            self._update_canvas3d(config.machine)

        # Update the control panel to use the new machine
        self.bottom_panel.set_machine(config.machine, self.machine_cmd)

        # Update the main WorkSurface to use the new size
        self.surface.set_machine(config.machine)

        # Show/hide camera toggle based on whether machine has cameras
        has_cameras = bool(
            config.machine and any(c.enabled for c in config.machine.cameras)
        )
        if self._surface_vis_overlay is not None:
            self._surface_vis_overlay.set_camera_visible(has_cameras)

        # Show/hide no-go zone toggle based on whether the machine has any
        has_nogo_zones = bool(config.machine and config.machine.nogo_zones)
        if self._surface_vis_overlay is not None:
            self._surface_vis_overlay.set_nogo_visible(has_nogo_zones)
        if self.canvas3d is not None and self._canvas3d_vis_overlay:
            self._canvas3d_vis_overlay.set_nogo_visible(has_nogo_zones)
            self._canvas3d_vis_overlay.set_nogo_visible(has_nogo_zones)

        self.surface.update_from_doc()
        self._apply_right_panel_visibility()
        self._update_machines_menu()
        self._update_macros_menu()
        self._update_setup_banner()

        # Check for any pending notifications from the new machine immediately
        if self._current_machine:
            self._on_machine_hours_changed(self._current_machine.machine_hours)

        self._update_actions_and_ui()
        self.apply_theme()

    def _on_machine_signals_changed(self, config):
        # Disconnect from the previously active machine, if any
        if self._current_machine:
            self._current_machine.state_changed.disconnect(
                self._on_machine_status_changed
            )
            self._current_machine.connection_status_changed.disconnect(
                self._on_connection_status_changed
            )
            self._current_machine.job_finished.disconnect(
                self._on_job_finished
            )
            self._current_machine.changed.disconnect(self._update_macros_menu)
            self._current_machine.machine_hours.changed.disconnect(
                self._on_machine_hours_changed
            )
            # The controller signal is sourced directly from the controller
            # object rather than proxied through the machine. When the active
            # machine is removed, its controller is torn down before this
            # handler runs, so accessing ``controller`` would lazily fail
            # with a ValueError. Skip the disconnect in that case: the
            # controller (and its signal) is already gone, so there is
            # nothing left to detach.
            if self._current_machine.has_controller:
                controller = self._current_machine.controller
                controller.laser_power_changed.disconnect(
                    self._on_laser_power_changed
                )

        self._current_machine = config.machine

        # Connect to the new active machine's signals
        if self._current_machine:
            self._current_machine.state_changed.connect(
                self._on_machine_status_changed
            )
            self._current_machine.connection_status_changed.connect(
                self._on_connection_status_changed
            )
            self._current_machine.job_finished.connect(self._on_job_finished)
            self._current_machine.changed.connect(self._update_macros_menu)
            self._current_machine.machine_hours.changed.connect(
                self._on_machine_hours_changed
            )
            self._current_machine.controller.laser_power_changed.connect(
                self._on_laser_power_changed
            )

    def _update_canvas3d(self, new_machine):
        if self.canvas3d is None:
            return
        if new_machine:
            viewport = ViewportConfig.from_machine(new_machine)
        else:
            viewport = ViewportConfig.default()
        self.canvas3d.set_machine(viewport=viewport)

    def apply_theme(self):
        """Reads the theme from config and applies it to the UI."""
        style_manager = Adw.StyleManager.get_default()
        config = get_context().config
        if config.theme == "light":
            style_manager.set_color_scheme(Adw.ColorScheme.FORCE_LIGHT)
        elif config.theme == "dark":
            style_manager.set_color_scheme(Adw.ColorScheme.FORCE_DARK)
        else:  # "system" or any other invalid value
            style_manager.set_color_scheme(Adw.ColorScheme.DEFAULT)
        get_context().theme.bind(self)

    def on_running_tasks_changed(self, sender, tasks, progress):
        self._update_actions_and_ui()
        self._update_status_message(tasks)

    def _update_status_message(self, tasks):
        if not tasks:
            self._status_message_label.set_visible(False)
            return

        oldest_task = tasks[0]
        message = oldest_task.get_message()
        status_text = message if message is not None else ""

        if status_text and len(tasks) > 1:
            status_text += _(" (+{tasks} more)").format(tasks=len(tasks) - 1)
        elif len(tasks) > 1:
            status_text = _("{tasks} tasks").format(tasks=len(tasks))

        self._status_message_label.set_text(status_text)
        self._status_message_label.set_visible(bool(status_text))

    def _update_actions_and_ui(self):
        config = get_context().config
        active_machine = config.machine
        am = self.action_manager
        doc = self.doc_editor.doc

        if not active_machine:
            am.get_action("export").set_enabled(False)
            am.get_action("machine-settings").set_enabled(False)
            am.get_action("machine-home").set_enabled(False)
            am.get_action("machine-frame").set_enabled(False)
            am.get_action("machine-frame-overscan").set_enabled(False)
            am.get_action("machine-frame-outline").set_enabled(False)
            am.get_action("machine-frame-outline-overscan").set_enabled(False)
            am.get_action("machine-send").set_enabled(False)
            am.get_action("machine-hold").set_enabled(False)
            am.get_action("machine-cancel").set_enabled(False)
            am.get_action("machine-clear-alarm").set_enabled(False)
            am.get_action("execute-macro").set_enabled(False)
            am.get_action("zero-here").set_enabled(False)
            am.get_action("move-head-here").set_enabled(False)

            self.toolbar.export_button.set_tooltip_text(
                _("Select a machine to enable G-code export")
            )
            self.toolbar.machine_warning_box.set_visible(False)
            self.surface.set_laser_dot_visible(False)
        else:
            device_status = active_machine.device_state.status
            conn_status = active_machine.connection_status
            state = active_machine.device_state
            active_driver = active_machine.driver
            is_dummy = isinstance(active_driver, NoDeviceDriver)

            can_export = (
                self.doc_editor.pipeline.can_generate_job()
                and not task_mgr.has_tasks()
                and not self.doc_editor.pipeline.is_data_stale
            )
            am.get_action("export").set_enabled(can_export)
            export_tooltip = _("Generate G-code")
            if task_mgr.has_tasks():
                export_tooltip = _(
                    "Cannot export while other tasks are running"
                )
            elif self.doc_editor.pipeline.is_data_stale:
                export_tooltip = _(
                    "Pipeline needs recalculation before export. "
                    "Press F5 to recalculate."
                )
            elif not doc.has_workpiece():
                export_tooltip = _("Add a workpiece to enable export")
            elif not self.doc_editor.pipeline.can_generate_job():
                export_tooltip = _(
                    "Add or enable a processing step to enable export"
                )
            self.toolbar.export_button.set_tooltip_text(export_tooltip)

            missing_driver = bool(
                active_machine.driver_name
                and find_driver_cls(active_machine.driver_name) is None
            )
            if missing_driver:
                self.toolbar.set_machine_warning(
                    _("Driver not available"),
                    error_description=_(
                        "The driver '{driver}' configured for machine "
                        "'{machine}' is not available. Open the machine "
                        "settings to select an available driver."
                    ).format(
                        driver=active_machine.driver_name,
                        machine=active_machine.name,
                    ),
                )
                self.toolbar.machine_warning_box.set_visible(True)
            elif active_driver and active_driver.state.error:
                self.toolbar.set_machine_warning(
                    active_driver.state.error.title,
                    active_driver.state.error.code,
                    active_driver.state.error.description,
                )
                self.toolbar.machine_warning_box.set_visible(True)
            else:
                self.toolbar.machine_warning_box.set_visible(False)
            am.get_action("machine-settings").set_enabled(True)

            # A job/task is running if the machine is not idle or a UI task is
            # active.
            machine_processing = (
                conn_status == TransportStatus.CONNECTED
                and device_status != DeviceStatus.IDLE
            )

            is_job_or_task_active = (
                machine_processing
                or task_mgr.has_tasks()
                or self.machine_cmd.is_job_running
            )

            am.get_action("machine-home").set_enabled(
                not is_job_or_task_active
            )

            can_frame = (
                active_machine.can_frame()
                and self.doc_editor.pipeline.can_generate_job()
                and not is_job_or_task_active
            )
            am.get_action("machine-frame").set_enabled(can_frame)
            am.get_action("machine-frame-overscan").set_enabled(can_frame)
            am.get_action("machine-frame-outline").set_enabled(can_frame)
            am.get_action("machine-frame-outline-overscan").set_enabled(
                can_frame
            )
            if not active_machine.can_frame():
                self.toolbar.frame_menu_button.main_button.set_tooltip_text(
                    _("Add a laser head to enable")
                )
            else:
                self.toolbar.frame_menu_button.main_button.set_tooltip_text(
                    _("Cycle laser head around the job")
                )

            send_sensitive = (
                not isinstance(active_driver, NoDeviceDriver)
                and (active_driver and not active_driver.state.error)
                and conn_status == TransportStatus.CONNECTED
                and self.doc_editor.pipeline.can_generate_job()
                and not is_job_or_task_active
                and not self.doc_editor.pipeline.is_data_stale
            )
            am.get_action("machine-send").set_enabled(send_sensitive)
            if self.doc_editor.pipeline.is_data_stale:
                self.toolbar.send_button.set_tooltip_text(
                    _(
                        "Pipeline needs recalculation before sending. "
                        "Press F5 to recalculate."
                    )
                )
            else:
                self.toolbar.send_button.set_tooltip_text(_("Send to machine"))

            hold_sensitive = device_status in (
                DeviceStatus.RUN,
                DeviceStatus.HOLD,
                DeviceStatus.CYCLE,
            )
            is_holding = device_status == DeviceStatus.HOLD
            am.get_action("machine-hold").set_enabled(hold_sensitive)
            am.get_action("machine-hold").set_state(
                GLib.Variant.new_boolean(is_holding)
            )
            if is_holding:
                self.toolbar.hold_button.set_child(self.toolbar.hold_on_icon)
                self.toolbar.hold_button.set_tooltip_text(_("Resume machine"))
            else:
                self.toolbar.hold_button.set_child(self.toolbar.hold_off_icon)
                self.toolbar.hold_button.set_tooltip_text(_("Pause machine"))

            cancel_sensitive = conn_status == TransportStatus.CONNECTED
            am.get_action("machine-cancel").set_enabled(cancel_sensitive)

            clear_alarm_sensitive = bool(
                device_status == DeviceStatus.ALARM
                or (active_driver and active_driver.state.error)
            )
            am.get_action("machine-clear-alarm").set_enabled(
                clear_alarm_sensitive
            )
            if clear_alarm_sensitive:
                self.toolbar.clear_alarm_button.add_css_class(
                    "suggested-action"
                )
            else:
                self.toolbar.clear_alarm_button.remove_css_class(
                    "suggested-action"
                )

            # Update focus button sensitivity
            head = active_machine.get_default_laser_head()
            can_focus = (
                head is not None
                and head.focus_power_percent > 0
                and not is_job_or_task_active
            )
            am.get_action("toggle-focus").set_enabled(can_focus)

            connected = conn_status == TransportStatus.CONNECTED
            self.surface.set_pointer_dot_state(
                active_machine.get_pointer_offset(),
                active_machine.pointer_alignment_enabled,
            )
            self.surface.set_laser_dot_visible(connected)
            if state and connected:
                pos = active_machine.get_beam_position()
                if pos is not None:
                    self.surface.set_laser_dot_position(*pos)

            # Set macro action sensitivity
            can_run_macros = connected and not is_job_or_task_active
            am.get_action("execute-macro").set_enabled(can_run_macros)

            # WCS UI
            is_g53 = (
                active_machine.active_wcs == active_machine.machine_space_wcs
            )

            # Allow zeroing if connected OR if it's the dummy driver
            can_zero = (
                (connected or is_dummy)
                and not is_g53
                and not is_job_or_task_active
            )
            am.get_action("zero-here").set_enabled(can_zero)

            can_move_head = (
                connected or is_dummy
            ) and not is_job_or_task_active
            am.get_action("move-head-here").set_enabled(can_move_head)

        # Update actions that don't depend on the machine state
        selected_elements = self.surface.get_selected_elements()
        has_selection = len(selected_elements) > 0
        can_rename_or_remove = has_selection or self._sidebar_item is not None

        am.get_action("undo").set_enabled(
            self.doc_editor.history_manager.can_undo()
        )
        am.get_action("redo").set_enabled(
            self.doc_editor.history_manager.can_redo()
        )
        am.get_action("cut").set_enabled(has_selection)
        am.get_action("copy").set_enabled(has_selection)
        am.get_action("paste").set_enabled(self.doc_editor.edit.can_paste())
        am.get_action("asset-paste").set_enabled(
            self.bottom_panel.asset_browser.can_paste_assets()
        )
        am.get_action("select_all").set_enabled(doc.has_workpiece())
        am.get_action("duplicate").set_enabled(has_selection)
        am.get_action("rename-item").set_enabled(can_rename_or_remove)
        am.get_action("remove").set_enabled(can_rename_or_remove)
        am.get_action("clear").set_enabled(doc.has_workpiece())

        # Update sensitivity for Grouping actions
        can_group = len(selected_elements) >= 2
        am.get_action("group").set_enabled(can_group)

        can_ungroup = any(
            isinstance(elem.data, Group) for elem in selected_elements
        )
        am.get_action("ungroup").set_enabled(can_ungroup)

        # Update sensitivity for 3D view actions
        is_3d_view_active = self.view_stack.get_visible_child_name() == "3d"
        can_show_3d = is_3d_view_active or canvas3d_initialized
        am.get_action("show_3d_view").set_enabled(can_show_3d)
        am.get_action("view_top").set_enabled(is_3d_view_active)
        am.get_action("view_front").set_enabled(is_3d_view_active)
        am.get_action("view_iso").set_enabled(is_3d_view_active)
        am.get_action("view_toggle_perspective").set_enabled(is_3d_view_active)

        # Update sensitivity for Arrangement actions
        can_distribute = len(self.surface.get_selected_workpieces()) >= 2
        am.get_action("align-h-center").set_enabled(has_selection)
        am.get_action("align-v-center").set_enabled(has_selection)
        am.get_action("align-left").set_enabled(has_selection)
        am.get_action("align-right").set_enabled(has_selection)
        am.get_action("align-top").set_enabled(has_selection)
        am.get_action("align-bottom").set_enabled(has_selection)
        am.get_action("spread-h").set_enabled(can_distribute)
        am.get_action("spread-v").set_enabled(can_distribute)
        self.toolbar.arrange_menu_button.set_sensitive(has_selection)

        # Update sensitivity for Tab buttons
        show_tabs_action = am.get_action("show_tabs")
        has_any_tabs = any(wp.tabs for wp in doc.all_workpieces)
        show_tabs_action.set_enabled(has_any_tabs)

    def on_machine_warning_clicked(self, sender):
        """Opens the machine settings dialog for the current machine."""
        self._present_machine_settings_dialog()

    def on_status_bar_clicked(self, sender):
        action = self.action_manager.get_action("toggle_bottom_panel")
        state = action.get_state()
        if state:
            new_state = not state.get_boolean()
            action.change_state(GLib.Variant.new_boolean(new_state))
        else:
            action.change_state(GLib.Variant.new_boolean(True))

    def show_bottom_panel_item(self, name: str) -> bool:
        """Shows the bottom panel with the named item active.

        Returns whether the item exists. Addons use this instead of
        reaching into the dock layout or opening a separate dialog.
        """
        if not self.bottom_panel.show_item(name):
            return False
        action = self.action_manager.get_action("toggle_bottom_panel")
        if action is not None:
            action.change_state(GLib.Variant.new_boolean(True))
        return True

    def on_toggle_bottom_panel_state_change(
        self, action: Gio.SimpleAction, value: GLib.Variant
    ):
        is_visible = value.get_boolean()
        action.set_state(value)

        if is_visible:
            self.bottom_panel.set_visible(True)
            full_height = self.vertical_paned.get_height()
            self.vertical_paned.set_position(
                full_height - self._last_bottom_panel_height
            )
            get_usage_tracker().track_page_view(
                "/bottom-panel/open", "Bottom Panel Opened"
            )
        else:
            self.bottom_panel.set_visible(False)

        self._save_bottom_panel()

    def on_toggle_right_panel_state_change(
        self, action: Gio.SimpleAction, value: GLib.Variant
    ):
        is_visible = value.get_boolean()
        action.set_state(value)
        get_context().config.set_right_panel_visible(is_visible)
        self._apply_right_panel_visibility()

    def on_toggle_sidebar_state_change(
        self, action: Gio.SimpleAction, value: GLib.Variant
    ):
        is_visible = value.get_boolean()
        action.set_state(value)
        self.sidebar.set_visible(is_visible)
        get_context().config.set_sidebar_visible(is_visible)
        if is_visible:
            GLib.idle_add(self._restore_sidebar_width)

    def _on_dialog_notification(self, sender, message: str = ""):
        """Shows a toast when requested by a child dialog."""
        toast = Adw.Toast.new(message)
        self._add_toast(toast)

    def on_quit_action(self, action, parameter):
        self.close()

    def do_close_request(self):
        """
        Handles the 'close-request' signal to check for unsaved changes.
        For GTK signals, returning True PREVENTS the default handler from
        running (i.e., stops the close). Returning False allows it.
        """
        if self.doc_editor.is_saved:
            return False  # Allow the window to close

        self.project_cmd.show_unsaved_changes_dialog(
            self._on_close_request_dialog_response
        )
        return True  # Prevent the window from closing until user responds

    def _on_close_request_dialog_response(self, response):
        """Callback for unsaved changes dialog in do_close_request."""
        if response == "cancel":
            return  # Do nothing, window remains open.

        if response == "discard":
            self.destroy()
            return

        if response == "save":
            self.project_cmd.on_save_project(None, None)
            if self.doc_editor.is_saved:
                self.destroy()

    def on_menu_import(self, action, param=None):
        start_interactive_import(self, self.doc_editor)

    def on_open_clicked(self, sender):
        self.on_menu_import(sender)

    def on_clear_clicked(self, action, param):
        self.doc_editor.edit.clear_all_items()

    def on_recalculate_clicked(self, action, param):
        self.doc_editor.pipeline.recalculate()

    def on_force_recalculate_clicked(self, action, param):
        self.doc_editor.pipeline.recalculate(force=True)

    def _run_sanity_check_and_proceed(self, proceed_callback):
        config = get_context().config
        machine = config.machine
        if not machine:
            proceed_callback()
            return

        checker = SanityChecker(machine)

        def _handle_ops(ops):
            report = checker.check(ops, mode=CheckMode.FAST)
            if report.is_clean:
                proceed_callback()
            else:
                dialog = SanityCheckDialog(
                    parent=self,
                    report=report,
                    on_proceed=proceed_callback,
                )
                dialog.present()

        existing = self.doc_editor.pipeline.get_existing_job_handle()
        if existing is not None:
            artifact_store = self.doc_editor.pipeline.artifact_store
            try:
                with artifact_store.checkout_handle(existing) as artifact:
                    if isinstance(artifact, JobArtifact):
                        _handle_ops(artifact.ops)
                        return
            except (OSError, KeyError, ValueError, AttributeError):
                logger.warning("Failed to run sanity check", exc_info=True)
            proceed_callback()
            return

        def _on_artifact_ready(handle, error):
            if error or not handle:
                proceed_callback()
                return
            try:
                artifact_store = self.doc_editor.pipeline.artifact_store
                with artifact_store.checkout_handle(handle) as artifact:
                    if isinstance(artifact, JobArtifact):
                        _handle_ops(artifact.ops)
                        return
            except (OSError, KeyError, ValueError, AttributeError):
                logger.warning("Failed to run sanity check", exc_info=True)
            proceed_callback()

        self.doc_editor.file.assemble_job_in_background(
            when_done=_on_artifact_ready
        )

    def on_export_clicked(self, action, param=None):
        def _proceed():
            initial_name = None
            if self.doc_editor.file_path:
                initial_name = f"{self.doc_editor.file_path.stem}.gcode"
            file_dialogs.show_export_gcode_dialog(
                self, self._on_save_dialog_response, initial_name
            )

        self._run_sanity_check_and_proceed(_proceed)

    def on_export_document_clicked(self, action, param=None):
        initial_name = "document.svg"
        if self.doc_editor.file_path:
            initial_name = f"{self.doc_editor.file_path.stem}.svg"
        file_dialogs.show_export_document_dialog(
            self, self._on_export_document_response, initial_name
        )

    def on_export_object_clicked(self, action, param=None):
        selected = self.surface.get_selected_workpieces()
        if len(selected) == 1:
            file_dialogs.show_export_object_dialog(
                self, self._on_export_object_response, selected[0]
            )
        else:
            self._on_editor_notification(
                self, _("Please select a single object to export.")
            )

    def _on_export_object_response(self, dialog, result, user_data):
        try:
            file = dialog.save_finish(result)
            if not file:
                return
            file_path = Path(file.get_path())

            selected = self.surface.get_selected_workpieces()
            if len(selected) != 1:
                return

            self.doc_editor.file.export_object_to_path(file_path, selected[0])

        except GLib.Error as e:
            if report_dialog_error("Exporting object", e):
                self._on_editor_notification(
                    self,
                    _("Error exporting object: {msg}").format(msg=e.message),
                )

    def _on_export_document_response(self, dialog, result, user_data):
        try:
            file = dialog.save_finish(result)
            if not file:
                return
            file_path = Path(file.get_path())
        except GLib.Error as e:
            if report_dialog_error("Exporting document", e):
                self._on_editor_notification(
                    self,
                    _("Error exporting document: {msg}").format(msg=e.message),
                )
            return

        self.doc_editor.file.export_document_to_path(file_path)

    def _on_save_dialog_response(self, dialog, result, user_data):
        try:
            file = dialog.save_finish(result)
            if not file:
                return
            file_path = Path(file.get_path())
        except GLib.Error as e:
            if report_dialog_error("Saving G-code", e):
                self._on_editor_notification(
                    self,
                    _("Error saving file: {msg}").format(msg=e.message),
                )
            return

        # This is now a non-blocking call.
        self.doc_editor.file.export_gcode_to_path(file_path)

    def on_home_clicked(self, action, param):
        config = get_context().config
        if not config.machine:
            return

        # Disable focus mode when homing
        focus_action = self.action_manager.get_action("toggle-focus")
        focus_state = focus_action.get_state()
        if focus_state and focus_state.get_boolean():
            focus_action.change_state(GLib.Variant.new_boolean(False))

        self.machine_cmd.home(config.machine)

    def on_move_head_here_clicked(self, action, param):
        config = get_context().config
        machine = config.machine
        if not machine:
            return

        pos = self.surface.right_click_machine_pos
        self.surface.right_click_machine_pos = None
        if not pos:
            self.bottom_panel.toggle_move_to_mode()
            return

        machine_x, machine_y = pos
        pointer_offset = (
            machine.get_pointer_offset()
            if machine.pointer_alignment_enabled
            else (0.0, 0.0)
        )
        x_off, y_off, _ = machine.panel.get_command_offset(
            wcs_offset=machine.get_active_wcs_offset(),
            wcs_is_workarea_origin=machine.wcs_origin_is_workarea_origin,
            extra_offset=pointer_offset,
        )
        self.machine_cmd.move_to(
            machine,
            machine_x - x_off,
            machine_y - y_off,
            speed=self.bottom_panel.jog_speed,
        )

    def _run_machine_job(self, job_coroutine: Coroutine):
        """
        Wraps a machine job coroutine in an asyncio.Task and handles
        its completion or failure.
        """
        fut = asyncio.run_coroutine_threadsafe(job_coroutine, task_mgr.loop)
        # Add a callback to handle the result (or exception) of the task
        fut.add_done_callback(self._on_job_future_done)

    def on_frame_clicked(self, action, param):
        self._start_frame_job(include_overscan=False, outline=False)

    def on_frame_overscan_clicked(self, action, param):
        self._start_frame_job(include_overscan=True, outline=False)

    def on_frame_outline_clicked(self, action, param):
        self._start_frame_job(include_overscan=False, outline=True)

    def on_frame_outline_overscan_clicked(self, action, param):
        self._start_frame_job(include_overscan=True, outline=True)

    def _start_frame_job(self, include_overscan: bool, outline: bool):
        config = get_context().config
        machine = config.machine
        if not machine:
            return

        # Disable focus mode when framing
        focus_action = self.action_manager.get_action("toggle-focus")
        focus_state = focus_action.get_state()
        if focus_state and focus_state.get_boolean():
            focus_action.change_state(GLib.Variant.new_boolean(False))

        # Get the coroutine object for the framing job
        job_coro = self.machine_cmd.frame_job(
            machine,
            on_progress=self._on_job_progress_updated,
            include_overscan=include_overscan,
            outline=outline,
        )
        # Run the job using the helper
        self._run_machine_job(job_coro)

    def on_send_clicked(self, action, param):
        config = get_context().config
        machine = config.machine
        if not machine:
            return

        def _proceed(pointer_dry_run: bool = False):
            focus_action = self.action_manager.get_action("toggle-focus")
            focus_state = focus_action.get_state()
            if focus_state and focus_state.get_boolean():
                focus_action.change_state(GLib.Variant.new_boolean(False))

            job_coro = self.machine_cmd.send_job(
                machine,
                on_progress=self._on_job_progress_updated,
                pointer_dry_run=pointer_dry_run,
            )
            self._run_machine_job(job_coro)

        def _confirm_pointer_alignment():
            # Jobs burn with the unshifted beam, so ask every time
            # while the user is aiming with the pointer dot.
            if machine.pointer_alignment_enabled:
                dialog = PointerAlignmentDialog(
                    parent=self,
                    on_proceed=_proceed,
                )
                dialog.present()
            else:
                _proceed()

        self._run_sanity_check_and_proceed(_confirm_pointer_alignment)

    def on_hold_state_change(
        self, action: Gio.SimpleAction, value: GLib.Variant
    ):
        """
        Handles the 'change-state' signal for the 'hold' action.
        This is the correct handler for a stateful action.
        """
        config = get_context().config
        if not config.machine:
            return
        is_requesting_hold = value.get_boolean()
        self.machine_cmd.set_hold(config.machine, is_requesting_hold)
        action.set_state(value)

    def on_cancel_clicked(self, action, param):
        config = get_context().config
        if not config.machine:
            return
        self.machine_cmd.cancel_job(config.machine)

    def on_clear_alarm_clicked(self, action, param):
        config = get_context().config
        if not config.machine:
            return
        self.machine_cmd.clear_alarm(config.machine)

    def on_toggle_focus_state_change(
        self, action: Gio.SimpleAction, value: GLib.Variant
    ):
        """
        Handles the 'change-state' signal for the 'toggle-focus' action.
        This toggles the laser focus mode on/off.
        """
        config = get_context().config
        if not config.machine:
            return

        is_focus_on = value.get_boolean()
        head = config.machine.get_default_laser_head()
        if head is None:
            action.set_state(GLib.Variant.new_boolean(False))
            return

        if is_focus_on:
            self.machine_cmd.set_focus_power(head, head.focus_power_percent)
        else:
            self.machine_cmd.set_focus_power(head, 0)
        action.set_state(value)

        # Update the toolbar button icon
        if is_focus_on:
            self.toolbar.focus_button.set_child(self.toolbar.focus_off_icon)
        else:
            self.toolbar.focus_button.set_child(self.toolbar.focus_on_icon)

    def _on_laser_power_changed(self, sender, *, head, percent):
        focus_action = self.action_manager.get_action("toggle-focus")
        if focus_action is None:
            return
        is_on = percent > 0
        focus_action.set_state(GLib.Variant.new_boolean(is_on))

    def on_elements_deleted(self, sender, elements: list[CanvasElement]):
        """Handles the deletion signal from the WorkSurface."""
        if self.sidebar.remove_selected_target_assignment():
            return
        items_to_delete = [
            elem.data for elem in elements if isinstance(elem.data, DocItem)
        ]
        if items_to_delete:
            self.doc_editor.edit.remove_items(
                items_to_delete, "Delete item(s)"
            )

    def on_cut_requested(self, sender, items: list[DocItem]):
        """Handles the 'cut-requested' signal from the WorkSurface."""
        self.doc_editor.edit.cut_items(items)
        self._update_actions_and_ui()

    def on_copy_requested(self, sender, items: list[DocItem]):
        """
        Handles the 'copy-requested' signal from the WorkSurface.
        """
        self.doc_editor.edit.copy_items(items)
        self._update_actions_and_ui()

    def on_paste_requested(self, sender, *args):
        """
        Handles the 'paste-requested' signal from the WorkSurface.
        Checks for image data on system clipboard first, then falls back
        to workpiece paste.
        """
        # Priority 1: Check if system clipboard contains image data
        if self.drag_drop_cmd.handle_clipboard_paste():
            return

        # Priority 2: Standard workpiece paste
        newly_pasted = self.doc_editor.edit.paste_items()
        if newly_pasted:
            self.surface.select_items(newly_pasted)
        self._update_actions_and_ui()

    def on_select_all(self, action, param):
        """
        Selects all top-level items (workpieces and groups) in the document.
        """
        self.surface.select_all()

    def on_duplicate_requested(self, sender, items: list[DocItem]):
        """
        Handles the 'duplicate-requested' signal from the WorkSurface.
        """
        newly_duplicated = self.doc_editor.edit.duplicate_items(items)
        if newly_duplicated:
            self.surface.select_items(newly_duplicated)

    def on_menu_cut(self, action, param):
        selection = self.surface.get_selected_items()
        if selection:
            self.doc_editor.edit.cut_items(list(selection))
            self._update_actions_and_ui()

    def on_menu_copy(self, action, param):
        selection = self.surface.get_selected_items()
        if selection:
            self.doc_editor.edit.copy_items(list(selection))
            self._update_actions_and_ui()

    def on_menu_duplicate(self, action, param):
        selection = self.surface.get_selected_items()
        if selection:
            newly_duplicated = self.doc_editor.edit.duplicate_items(
                list(selection)
            )
            self.surface.select_items(newly_duplicated)

    def on_menu_rename(self, action, param):
        items = self._action_items()
        if len(items) != 1 or not isinstance(items[0], DocItem):
            return
        if self.sidebar.start_rename(items[0].uid):
            return
        self.item_props_widget.begin_rename()

    def on_menu_remove(self, action, param):
        if self.sidebar.remove_selected_target_assignment():
            return
        items = self._action_items()
        if len(items) == 1 and isinstance(items[0], Setup):
            if self.doc_editor.setup.delete_setup(items[0]):
                self._sidebar_item = None
            return
        if items:
            self.doc_editor.edit.remove_items(list(items))
            self._sidebar_item = None

    def show_about_dialog(self, action, param):
        dialog = AboutDialog(transient_for=self)
        dialog.present()

    def _prompt_app_update(self, installer_path: Path, version: str):
        """Asks the user to install a downloaded app update.

        On confirmation, Rayforge closes, the installer replaces the
        running version, and Rayforge starts again.
        """
        dialog = Adw.MessageDialog(
            transient_for=self,
            heading=_("Update to Rayforge {version}?").format(version=version),
            body=_(
                "Rayforge will close, install the update and start again.\n\n"
                "Windows may warn that the publisher is unknown because the "
                "installer is not code-signed. Choose “More info”, then "
                "“Run anyway” to continue. The downloaded package is the "
                "official one from the Rayforge release page."
            ),
        )
        dialog.add_response("cancel", _("_Later"))
        dialog.add_response("install", _("_Update"))
        dialog.set_default_response("install")
        dialog.set_close_response("cancel")
        dialog.set_response_appearance(
            "install", Adw.ResponseAppearance.SUGGESTED
        )

        def on_response(d, response_id):
            d.destroy()
            if response_id != "install":
                return
            app = cast(Any, self.get_application())
            if app is not None:
                app.request_install_update(installer_path)

        dialog.connect("response", on_response)
        dialog.present()

    def on_donate_clicked(self, action, param):
        webbrowser.open("https://www.patreon.com/c/knipknap")

    def on_save_debug_log(self, action, param):
        DebugLogDialog(
            parent=self,
            editor=self.doc_editor,
            on_saved=lambda name: self._on_editor_notification(
                self,
                _("Debug log saved to {path}").format(path=name),
            ),
            on_error=lambda msg: self._on_editor_notification(self, msg),
        ).present()

    def show_settings(self, action, param):
        self._present_settings_window()

    def on_manage_machines_clicked(self, action, param):
        """Opens the Machines page of the application settings."""
        self._present_settings_window(initial_page="machines")

    def _present_settings_window(self, initial_page: str = "general"):
        dialog = SettingsWindow(initial_page=initial_page, transient_for=self)
        dialog.present()
        dialog.connect("close-request", self._on_settings_dialog_closed)

    def present_addon_settings(self, addon_name: str) -> bool:
        """Opens Settings on an addon's own page.

        The place an addon sends a user who needs to configure it — from
        a dialog footer link, or a message about a missing API key.
        Returns False when the addon contributes no settings page, so a
        caller can fall back to the general page.
        """
        dialog = SettingsWindow(transient_for=self)
        dialog.present()
        dialog.connect("close-request", self._on_settings_dialog_closed)
        if not dialog.select_addon_page(addon_name):
            logger.warning(
                "Addon %r has no settings page; opened the general page",
                addon_name,
            )
            return False
        return True

    def open_app_settings(self, page: str = "general") -> None:
        """Opens the application Settings on a built-in page.

        The place an addon points at configuration it does not own — a
        service it contributes a provider for, for instance. ``page`` is
        one of the Settings dialog's built-in page ids, such as "ai".
        """
        self._present_settings_window(initial_page=page)

    def _present_machine_settings_dialog(
        self, initial_page: str | None = None
    ):
        """Opens the machine settings dialog for the current machine.

        Only one instance is allowed; re-opening presents the existing
        dialog instead of creating a new one.
        """
        config = get_context().config
        if not config.machine:
            return
        if (
            self._machine_settings_dialog is not None
            and self._machine_settings_dialog.machine is config.machine
        ):
            if initial_page:
                self._machine_settings_dialog.select_page(initial_page)
            self._machine_settings_dialog.present()
            return
        if self._machine_settings_dialog is not None:
            # The active machine changed; drop the stale dialog so only
            # one instance exists at a time.
            self._machine_settings_dialog.close()
            self._machine_settings_dialog = None
        dialog = MachineSettingsDialog(
            machine=config.machine,
            transient_for=self,
            initial_page=initial_page,
        )
        self._machine_settings_dialog = dialog
        dialog.connect(
            "close-request", self._on_machine_settings_dialog_closed
        )
        dialog.present()

    def _on_machine_settings_dialog_closed(self, dialog, *args) -> bool:
        if self._machine_settings_dialog is dialog:
            self._machine_settings_dialog = None
        return False

    def show_machine_settings(self, action, param):
        """Opens the machine settings dialog for the current machine."""
        self._present_machine_settings_dialog()

    def _on_settings_dialog_closed(self, dialog):
        logger.debug("Settings dialog closed")
        self.surface.grab_focus()  # re-enables keyboard shortcuts

    def _on_job_time_updated(self, sender, *, total_seconds):
        self._time_estimate_overlay.set_estimated_time(total_seconds)
        if self._canvas3d_time_overlay is not None:
            self._canvas3d_time_overlay.set_estimated_time(total_seconds)
