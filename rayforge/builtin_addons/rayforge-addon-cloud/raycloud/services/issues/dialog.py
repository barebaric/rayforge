"""The Report an Issue dialog."""

from __future__ import annotations

import asyncio
import base64
import logging
from gettext import gettext as _
from pathlib import Path

from gi.repository import Adw, Gtk

import rayforge
from rayforge.context import get_context
from rayforge.shared.tasker import task_mgr
from rayforge.ui_gtk.shared.gtk import apply_css
from rayforge.ui_gtk.shared.patched_dialog_window import PatchedDialogWindow

from ...provider import CloudProvider, CloudServiceError
from ...settings import load_settings, save_settings
from .service import IssueResult, IssueService

logger = logging.getLogger(__name__)

DEFAULT_WIDTH = 620
DEFAULT_HEIGHT = 520

css = """
.issue-text-scrolled {
    background-color: alpha(@window_fg_color, 0.05);
    border-radius: 4px;
}
.issue-text-scrolled textview {
    background: transparent;
}
"""

apply_css(css)


class IssueDialog(PatchedDialogWindow):
    """Collects a report and opens a GitHub issue through Rayforge Cloud."""

    def __init__(self, parent, editor=None):
        super().__init__(
            transient_for=parent,
            skip_usage_tracking=True,
            default_width=DEFAULT_WIDTH,
            default_height=DEFAULT_HEIGHT,
        )
        self.set_title(_("Report an Issue"))
        self._editor = editor
        self._busy = False

        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.set_content(content)
        content.append(self._build_header())

        form = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        form.set_margin_start(24)
        form.set_margin_end(24)
        form.set_margin_top(18)
        form.set_margin_bottom(18)
        form.set_vexpand(True)
        content.append(form)

        title_label = Gtk.Label(label=_("Title"))
        title_label.set_xalign(0)
        title_label.add_css_class("heading")
        form.append(title_label)

        self._title = Gtk.Entry()
        self._title.set_placeholder_text(_("A short summary of the problem"))
        form.append(self._title)

        description = Gtk.Label(label=_("What went wrong?"))
        description.set_xalign(0)
        description.add_css_class("heading")
        form.append(description)

        self._description = Gtk.TextView()
        self._description.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self._description.set_top_margin(6)
        self._description.set_bottom_margin(6)
        self._description.set_left_margin(6)
        self._description.set_right_margin(6)
        description_scroll = Gtk.ScrolledWindow()
        description_scroll.set_policy(
            Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC
        )
        description_scroll.set_min_content_height(120)
        description_scroll.set_max_content_height(220)
        description_scroll.set_propagate_natural_height(True)
        description_scroll.add_css_class("issue-text-scrolled")
        description_scroll.set_child(self._description)
        form.append(description_scroll)

        self._contact = Gtk.Entry()
        self._contact.set_placeholder_text(_("Email (optional)"))
        form.append(self._contact)

        notes = Gtk.Label(label=_("Additional notes (optional)"))
        notes.set_xalign(0)
        form.append(notes)

        self._notes = Gtk.TextView()
        self._notes.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self._notes.set_top_margin(6)
        self._notes.set_bottom_margin(6)
        self._notes.set_left_margin(6)
        self._notes.set_right_margin(6)
        notes_scroll = Gtk.ScrolledWindow()
        notes_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        notes_scroll.set_min_content_height(70)
        notes_scroll.set_max_content_height(140)
        notes_scroll.set_propagate_natural_height(True)
        notes_scroll.add_css_class("issue-text-scrolled")
        notes_scroll.set_child(self._notes)
        form.append(notes_scroll)

        self._include_project = Adw.SwitchRow(
            title=_("Include current project"),
            subtitle=_("Add the current project file to the debug dump"),
        )
        self._include_project.set_active(False)
        project_group = Adw.PreferencesGroup()
        project_group.add(self._include_project)
        form.append(project_group)

        hint = Gtk.Label(
            label=_(
                "Your version and debug archive are attached automatically. "
                "The current project is only included if selected above."
            )
        )
        hint.set_xalign(0)
        hint.set_wrap(True)
        hint.add_css_class("dim-label")
        hint.add_css_class("caption")
        form.append(hint)

        self._status = Gtk.Label()
        self._status.set_xalign(0)
        self._status.set_wrap(True)
        self._status.set_selectable(True)
        form.append(self._status)

    def _build_header(self) -> Adw.HeaderBar:
        header = Adw.HeaderBar()
        cancel = Gtk.Button(label=_("Cancel"))
        cancel.connect("clicked", lambda *_: self.close())
        header.pack_start(cancel)
        self._send_button = Gtk.Button(label=_("Send Report"))
        self._send_button.add_css_class("suggested-action")
        self._send_button.connect("clicked", self._on_send)
        header.pack_end(self._send_button)
        return header

    def _on_send(self, _button) -> None:
        if self._busy:
            return
        title = self._title.get_text().strip()
        if not title:
            self._show_status(_("Please add a title."), error=True)
            return
        buffer = self._description.get_buffer()
        description = buffer.get_text(
            buffer.get_start_iter(), buffer.get_end_iter(), False
        ).strip()
        if not description:
            self._show_status(
                _("Please describe what went wrong."), error=True
            )
            return
        buffer = self._notes.get_buffer()
        notes = buffer.get_text(
            buffer.get_start_iter(), buffer.get_end_iter(), False
        ).strip()
        contact = self._contact.get_text().strip()
        self._set_busy(True)
        self._show_status(_("Sending report..."))
        future = asyncio.run_coroutine_threadsafe(
            self._send(
                title,
                description,
                notes,
                contact,
                self._include_project.get_active(),
            ),
            task_mgr.loop,
        )
        future.add_done_callback(self._on_done)

    async def _send(
        self,
        title: str,
        description: str,
        notes: str,
        contact: str,
        include_project: bool,
    ) -> IssueResult:
        cloud_settings = load_settings()
        provider = CloudProvider(cloud_settings)
        issued = await provider.ensure_ready(label=_("Issue Report"))
        if issued:
            save_settings(cloud_settings)
        editor = self._editor if include_project else None
        manager = get_context().debug_dump_manager
        archive = await asyncio.to_thread(manager.create_dump_archive, editor)
        if archive is None:
            raise RuntimeError(_("Rayforge could not create a debug dump."))
        archive_path = Path(archive)
        try:
            debug_dump = await asyncio.to_thread(
                manager.read_archive_text, archive_path
            )
            archive_bytes = await asyncio.to_thread(archive_path.read_bytes)
        finally:
            try:
                archive_path.unlink()
            except OSError:
                logger.debug(
                    "Could not remove %s", archive_path, exc_info=True
                )
        service = IssueService(provider)
        return await service.report(
            title=title,
            description=description,
            version=rayforge.__version__ or "unknown",
            debug_dump=debug_dump,
            debug_dump_zip=base64.b64encode(archive_bytes).decode("ascii"),
            contact=contact,
            notes=notes,
        )

    def _on_done(self, future) -> None:
        try:
            result = future.result()
        except CloudServiceError as error:
            task_mgr.schedule_on_main_thread(self._show_error, str(error))
            return
        except Exception as error:
            logger.exception("Issue report failed")
            task_mgr.schedule_on_main_thread(
                self._show_error, _("Could not send the report: %s") % error
            )
            return
        task_mgr.schedule_on_main_thread(self._show_success, result)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._send_button.set_sensitive(not busy)

    def _show_status(self, message: str, error: bool = False) -> None:
        self._status.set_text(message)
        if error:
            self._status.add_css_class("error")
        else:
            self._status.remove_css_class("error")

    def _show_error(self, message: str) -> None:
        self._set_busy(False)
        self._show_status(message, error=True)

    def _show_success(self, result: IssueResult) -> None:
        self._set_busy(False)
        self._show_status(_("Issue #%d created.") % result.number)
        if result.url:
            link = Gtk.LinkButton.new_with_label(result.url, result.url)
            link.set_halign(Gtk.Align.START)
            parent = self._status.get_parent()
            if isinstance(parent, Gtk.Box):
                parent.append(link)
