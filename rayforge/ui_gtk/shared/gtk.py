import logging
from collections.abc import Callable
from gettext import gettext as _
from pathlib import Path
from typing import cast

from gi.repository import Adw, Gdk, Gio, GLib, Gtk

from ...image.registry import FileFilter
from ...shared.util.once import once_per_object
from ..icons import get_icon

logger = logging.getLogger(__name__)


def display_path(path: Path) -> str:
    """Abbreviate the user's home directory to ``~`` for display."""
    try:
        relative = path.resolve().relative_to(Path.home())
    except ValueError:
        return str(path)
    return f"~/{relative}"


def open_folder_in_file_browser(path: Path) -> None:
    """
    Open a folder in the file browser of the operating system.

    Raises:
        GLib.Error: If no application is registered for the URI.
    """
    Gio.AppInfo.launch_default_for_uri(path.resolve().as_uri(), None)


def create_folder_row(
    title: str, path: Path, on_open: Callable[[], None]
) -> Adw.ActionRow:
    """
    Create an activatable row that opens a folder.

    The row shows the folder path as its subtitle, so the user sees
    which folder is opened before activating it.
    """
    row = Adw.ActionRow(
        title=title,
        subtitle=display_path(path),
        activatable=True,
    )
    row.add_suffix(get_icon("open-in-new-symbolic"))
    row.connect("activated", lambda _row: on_open())
    return row


def get_monitor_geometry() -> Gdk.Rectangle | None:
    """
    Returns a rectangle for the current monitor dimensions. If not found,
    may return None.
    """
    display = Gdk.Display.get_default()
    if not display:
        return None

    monitors = display.get_monitors()
    if not monitors:
        return None
    monitor = cast(Gdk.Monitor, monitors[0])

    # Try to get the monitor under the cursor (heuristic for active
    # monitor). Note: Wayland has no concept of "primary monitor"
    # anymore, so Gdk.get_primary_monitor() is obsolete.
    # Fallback to the first monitor if no monitor is found under the cursor
    seat = display.get_default_seat()
    if not seat:
        return monitor.get_geometry()

    pointer = seat.get_pointer()
    if not pointer:
        return monitor.get_geometry()

    surface, _x, _y = pointer.get_surface_at_position()
    if not surface:
        return monitor.get_geometry()

    monitor_under_mouse = display.get_monitor_at_surface(surface)
    if not monitor_under_mouse:
        return monitor.get_geometry()

    return monitor_under_mouse.get_geometry()


def get_screen_size() -> tuple[int, int] | None:
    """Get the current monitor's screen size as (width, height)."""
    geometry = get_monitor_geometry()
    if not geometry:
        return None
    return (geometry.width, geometry.height)


@once_per_object
def apply_css(css: str):
    provider = Gtk.CssProvider()
    provider.load_from_string(css)
    display = Gdk.Display.get_default()
    if not display:
        logger.warning("No default Gdk display found. CSS may not apply.")
        return
    Gtk.StyleContext.add_provider_for_display(
        display,
        provider,
        Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
    )


def file_filter_to_gtk(
    filt: FileFilter, translate: bool = True
) -> Gtk.FileFilter:
    """
    Convert a FileFilter dataclass to a Gtk.FileFilter.

    Args:
        filt: The FileFilter to convert.
        translate: Whether to translate the label using gettext.

    Returns:
        A configured Gtk.FileFilter instance.
    """
    gtk_filter = Gtk.FileFilter()
    label = _(filt.label) if translate else filt.label
    gtk_filter.set_name(label)
    for ext in filt.extensions:
        gtk_filter.add_pattern(f"*{ext}")
    for mime_type in filt.mime_types:
        gtk_filter.add_mime_type(mime_type)
    return gtk_filter


def report_dialog_error(context: str, error: GLib.Error) -> bool:
    """
    Logs a failed file chooser operation, ignoring user cancellations.

    Returns True for real failures, which are logged with their message
    and may deserve a user-visible report; False when the user simply
    cancelled the dialog.
    """
    if error.matches(Gio.io_error_quark(), Gio.IOErrorEnum.CANCELLED):
        return False
    logger.error(f"{context}: {error.message}")
    return True
