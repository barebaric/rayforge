"""Registers files in the system-wide list of recently used files.

GTK only records a file as recently used when the application asks it
to. The file chooser does not do that on its own: when a desktop portal
serves the chooser, the portal registers the picked file under its own
name, so the entry is attributed to the portal rather than to us, and
without a portal nothing is registered at all. Every path the user hands
to Rayforge is therefore registered here explicitly.

Re-registering a file that is already in the list is not enough to move
it to the top. `Gtk.RecentManager.add_full()` updates the entry in place
and leaves its "visited" timestamp alone, while the chooser lists the
entries in the order the bookmark file returns them and only ever shows
the first 50. A file that was first seen long ago therefore stays at its
old position and drops out of the visible list as newer files arrive. The
entry is removed before it is added again so that it becomes the newest.
"""

import logging
import shutil
import sys
from pathlib import Path

from gi.repository import GLib, Gtk

logger = logging.getLogger(__name__)


def _app_exec() -> str:
    """
    Returns the command line used to reopen a file from the recent list.

    The launcher is resolved through PATH so that installed builds record
    the same command the desktop entry uses. A development checkout has no
    launcher on PATH, so it falls back to the interpreter running the app.
    """
    launcher = shutil.which("rayforge")
    if launcher:
        return f'"{launcher}" %f'
    return f'"{sys.executable}" %f'


def add_recent_file(win, file_path: Path, mime_type: str) -> bool:
    """
    Records a file in the Gtk.RecentManager, keeping its MIME type.

    Args:
        win: The window whose recent manager and application are used.
        file_path: Path of the file that was opened or imported.
        mime_type: MIME type the file was handled as, which may differ
                   from the type the system database guesses for it.

    Returns:
        True if the file was registered.
    """
    app = win.get_application()
    if not app:
        logger.warning("Could not get application to register recent file.")
        return False

    app_id = app.get_application_id()
    if not app_id:
        logger.warning(
            "Application ID is not set, cannot register recent file."
        )
        return False

    recent_data = Gtk.RecentData()
    recent_data.display_name = file_path.name
    recent_data.mime_type = mime_type
    recent_data.app_name = app_id
    recent_data.app_exec = _app_exec()

    uri = file_path.resolve().as_uri()

    # Drop an existing entry first: adding it again only refreshes the
    # entry in place and keeps its old position in the list, which the
    # chooser truncates to the newest 50 entries.
    manager = win.recent_manager
    try:
        manager.remove_item(uri)
    except GLib.Error:
        pass

    if not manager.add_full(uri, recent_data):
        logger.warning(f"Could not register recent file: {file_path}")
        return False

    return True
