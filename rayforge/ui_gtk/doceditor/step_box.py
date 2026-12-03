from gettext import gettext as _
from typing import TYPE_CHECKING

from blinker import Signal
from gi.repository import Gtk, Pango

from ...context import get_context
from ...core.step import Step
from ...core.undo.property_cmd import ChangePropertyCommand
from ..icons import get_icon
from ..shared.number_badge import NumberBadge
from ..shared.tag import TagWidget
from .step_settings.dialog import StepSettingsDialog

if TYPE_CHECKING:
    from ...doceditor.editor import DocEditor


class StepBox(Gtk.Box):
    def __init__(
        self,
        editor: "DocEditor",
        step: Step,
        step_number: int = 0,
    ):
        super().__init__(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        self.set_margin_start(4)
        self.set_margin_end(4)
        self.set_margin_top(4)
        self.set_margin_bottom(4)
        self.editor = editor
        self.doc = editor.doc
        self.step = step
        self.step_number = step_number
        self.delete_clicked = Signal()

        self.badge = NumberBadge(step_number)
        self.badge.set_valign(Gtk.Align.CENTER)
        self.append(self.badge)

        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        content.set_hexpand(True)
        content.set_valign(Gtk.Align.CENTER)
        self.append(content)

        title_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        content.append(title_row)

        self.title_label = Gtk.Label(xalign=0)
        self.title_label.set_ellipsize(Pango.EllipsizeMode.END)
        self.title_label.set_max_width_chars(40)
        self.title_label.set_hexpand(True)
        title_row.append(self.title_label)

        self.mode_tag = TagWidget(active=False)
        self.mode_tag_label = Gtk.Label()
        self.mode_tag.append(self.mode_tag_label)
        title_row.append(self.mode_tag)

        self.speed_warning_icon = get_icon("warning-symbolic")
        self.speed_warning_icon.add_css_class("warning")
        self.speed_warning_icon.set_valign(Gtk.Align.CENTER)
        self.speed_warning_icon.set_visible(False)
        title_row.append(self.speed_warning_icon)

        self.subtitle_label = Gtk.Label(xalign=0)
        self.subtitle_label.add_css_class("caption")
        self.subtitle_label.add_css_class("dim-label")
        self.subtitle_label.set_ellipsize(Pango.EllipsizeMode.END)
        self.subtitle_label.set_max_width_chars(40)
        self.subtitle_label.set_hexpand(True)
        content.append(self.subtitle_label)

        self.enabled_switch = Gtk.Switch()
        self.enabled_switch.set_active(step.enabled)
        self.enabled_switch.set_tooltip_text(
            _("Include this step in the generated job")
        )
        self.enabled_switch.set_valign(Gtk.Align.CENTER)
        self.append(self.enabled_switch)
        self.enabled_switch.connect("state-set", self.on_switch_state_set)

        button = Gtk.Button()
        button.set_child(get_icon("settings-symbolic"))
        button.set_valign(Gtk.Align.CENTER)
        self.append(button)
        button.connect("clicked", self.on_button_properties_clicked)

        button = Gtk.Button()
        button.set_child(get_icon("delete-symbolic"))
        button.set_valign(Gtk.Align.CENTER)
        self.append(button)
        button.connect("clicked", self.on_button_delete_clicked)

        self.step.updated.connect(self.on_step_changed)
        self.step.renamed.connect(self.on_step_renamed)
        self.step.visibility_changed.connect(self.on_step_changed)
        get_context().config.changed.connect(self.on_step_changed)
        self.on_step_changed(self.step)

    def do_destroy(self):
        """Overrides GObject.Object.do_destroy to disconnect signals."""
        self.step.updated.disconnect(self.on_step_changed)
        self.step.renamed.disconnect(self.on_step_renamed)
        self.step.visibility_changed.disconnect(self.on_step_changed)
        get_context().config.changed.disconnect(self.on_step_changed)

    def set_step_number(self, number: int):
        self.step_number = number
        self.badge.set_number(number)

    def on_step_changed(self, sender, **kwargs):
        self.title_label.set_text(self.step.name)
        self.subtitle_label.set_text(self.step.get_summary())

        mode = self.step.get_operation_mode_short()
        if mode:
            self.mode_tag.set_visible(True)
            self.mode_tag_label.set_text(mode)
        else:
            self.mode_tag.set_visible(False)

        is_enabled = self.step.enabled
        self.enabled_switch.set_active(is_enabled)
        self.badge.set_dimmed(not is_enabled)
        self._update_badge_color()
        self._update_speed_warning()

    def on_step_renamed(self, sender):
        self.title_label.set_text(self.step.name)

    def _update_speed_warning(self):
        """Warn when the step has configuration issues.

        A step may be loaded from a project (or from a faster machine)
        that configured a higher speed than the active machine allows.
        The box shows a warning icon explaining the problems on hover.
        """
        warnings = self.step.check(get_context().machine)
        active = bool(warnings)
        self.speed_warning_icon.set_visible(active)
        self.speed_warning_icon.set_tooltip_text(
            "\n".join(warnings) if active else ""
        )

    def _update_badge_color(self):
        if not self.step.enabled:
            self.badge.set_color(None)
            return

        machine = get_context().machine
        if not machine or not machine.heads:
            self.badge.set_color(None)
            return
        head = self.step.get_selected_head(machine)
        color = self.step.get_operation_color(head) if head else None
        self.badge.set_color(color)

    def on_switch_state_set(self, switch, state):
        command = ChangePropertyCommand(
            target=self.step,
            property_name="enabled",
            new_value=state,
            setter_method_name="set_enabled",
            name=_("Enable step"),
        )
        self.doc.history_manager.execute(command)

    def on_button_properties_clicked(self, button):
        StepSettingsDialog.present_for_step(
            self.editor, self.step, self.get_root()
        )

    def on_button_delete_clicked(self, button):
        self.delete_clicked.send(self, step=self.step)
