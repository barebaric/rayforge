import logging
from collections.abc import Callable
from gettext import gettext as _
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from gi.repository import Adw, Gio, GLib, Gtk

from ..config import LOG_DIR
from ..context import get_context
from ..debug import DebugDumpManager
from .icons import get_icon
from .shared.gtk import report_dialog_error

if TYPE_CHECKING:
    from ..doceditor.editor import DocEditor

logger = logging.getLogger(__name__)


def _display_path(path: Path) -> str:
    """Abbreviate the user's home directory to ``~`` for display."""
    try:
        relative = path.resolve().relative_to(Path.home())
    except ValueError:
        return str(path)
    return f"~/{relative}"


def _open_folder_in_file_browser(path: Path) -> None:
    """
    Open a folder in the file browser of the operating system.

    Raises:
        GLib.Error: If no application is registered for the URI.
    """
    Gio.AppInfo.launch_default_for_uri(path.resolve().as_uri(), None)


class DebugLogDialog(Adw.MessageDialog):
    """
    Dialog shown before creating a debug dump archive.
    Lets the user choose whether to include the current
    project in the archive.
    """

    def __init__(
        self,
        parent: Gtk.Window,
        editor: Optional["DocEditor"] = None,
        on_saved: Callable[[str], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ):
        super().__init__(transient_for=parent)
        self._editor = editor
        self._parent = parent
        self._on_saved = on_saved
        self._on_error = on_error

        self.set_heading(_("Save Debug Log"))
        self.set_body(
            _(
                "Create a ZIP archive with log files and system "
                "information for troubleshooting."
            ),
        )

        self._include_switch = Adw.SwitchRow(
            title=_("Include current project"),
            subtitle=_("Add the current project file to the debug archive"),
        )
        self._include_switch.set_active(True)

        self._log_folder_row = Adw.ActionRow(
            title=_("Session Log Folder"),
            subtitle=_display_path(LOG_DIR),
            activatable=True,
        )
        self._log_folder_row.set_tooltip_text(
            _("Open the folder containing the logs of older sessions")
        )
        self._log_folder_row.add_suffix(get_icon("open-in-new-symbolic"))
        self._log_folder_row.connect("activated", self._on_open_log_folder)

        list_box = Gtk.ListBox(css_classes=["boxed-list"])
        list_box.set_selection_mode(Gtk.SelectionMode.NONE)
        list_box.append(self._include_switch)
        list_box.append(self._log_folder_row)

        content_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        content_box.set_margin_top(12)
        content_box.append(list_box)
        self.set_extra_child(content_box)

        self.add_response("cancel", _("Cancel"))
        self.add_response("save", _("_Save"))
        self.set_default_response("save")
        self.set_close_response("cancel")
        self.set_response_appearance("save", Adw.ResponseAppearance.SUGGESTED)

        self.connect("response", self._on_response)

    @property
    def include_project(self) -> bool:
        return self._include_switch.get_active()

    def _on_open_log_folder(self, row):
        try:
            _open_folder_in_file_browser(LOG_DIR)
        except GLib.Error as e:
            logger.error(f"Failed to open the log folder: {e.message}")
            if self._on_error:
                self._on_error(
                    _("Could not open the log folder: {error}").format(
                        error=e.message
                    )
                )

    def _create_archive(self) -> Path | None:
        editor = self._editor if self.include_project else None
        return get_context().debug_dump_manager.create_dump_archive(
            editor=editor,
        )

    def _on_response(self, dialog, response_id):
        self.destroy()
        if response_id != "save":
            return

        archive_path = self._create_archive()

        if not archive_path:
            if self._on_error:
                self._on_error(_("Failed to create debug archive."))
            return

        file_dialog = Gtk.FileDialog.new()
        file_dialog.set_title(_("Save Debug Log"))
        file_dialog.set_initial_name(archive_path.name)

        def save_callback(file_dialog, result):
            try:
                destination_file = file_dialog.save_finish(result)
                if destination_file:
                    destination_path = Path(destination_file.get_path())
                    DebugDumpManager.save_archive_to(
                        archive_path, destination_path
                    )
                    if self._on_saved:
                        self._on_saved(destination_path.name)
                    return
            except GLib.Error as e:
                if (
                    report_dialog_error("Saving debug log", e)
                    and self._on_error
                ):
                    self._on_error(
                        _("Error saving file: {msg}").format(msg=e.message)
                    )
            except OSError as e:
                if self._on_error:
                    self._on_error(
                        _("An unexpected error occurred: {error}").format(
                            error=e
                        )
                    )
            finally:
                if archive_path.exists():
                    archive_path.unlink()

        file_dialog.save(self._parent, None, save_callback)
