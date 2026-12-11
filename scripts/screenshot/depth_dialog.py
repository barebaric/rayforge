"""
Screenshot: The Generate Depth Map dialog.

Usage: pixi run screenshot addon:cloud:depthmap
"""

import logging
import os
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image
from utils import (
    get_target,
    restore_config,
    run_on_main_thread,
    set_window_size,
    take_screenshot,
    wait_for_settled,
)

from rayforge.uiscript import app, win

logger = logging.getLogger(__name__)

TARGET = get_target("addon:cloud:depthmap")

# The addon is loaded by path at runtime, not importable by name; the
# tests' root conftest puts builtin addon directories on sys.path too.
ADDON_DIR = (
    Path(__file__).parent.parent.parent
    / "rayforge"
    / "builtin_addons"
    / "rayforge-addon-cloud"
)
sys.path.insert(0, str(ADDON_DIR))

EXAMPLE_IMAGE = (
    Path(__file__).parent.parent.parent
    / "website"
    / "static"
    / "images"
    / "image-edit-invert-before.webp"
)


def _import_example_image() -> Path:
    """Imports a photo and returns the temp path to clean up later."""
    fd, png_path = tempfile.mkstemp(prefix="rayforge-shot-", suffix=".png")
    os.close(fd)
    Image.open(EXAMPLE_IMAGE).save(png_path, format="PNG")
    win.doc_editor.file.load_file_from_path(Path(png_path), "image/png", None)
    return Path(png_path)


def _select_first_part():
    """Selects the single imported part."""
    win.surface.update_from_doc()
    items = win.doc_editor.doc.get_top_level_items()
    if items:
        win.surface.select_items(items)
    return items


@restore_config
def main():
    set_window_size(win, 1400, 1000)

    png_path = run_on_main_thread(_import_example_image)
    if not wait_for_settled(win, timeout=10):
        logger.error("Document did not settle in time")
        app.quit_idle()
        return
    png_path.unlink(missing_ok=True)

    items = run_on_main_thread(_select_first_part)
    if not items:
        logger.error("No items found in document")
        app.quit_idle()
        return

    from raycloud.services.depthmap.dialog import DepthMapDialog

    def open_dialog():
        selection = win.surface.get_selected_workpieces()
        if not selection:
            return None
        dialog = DepthMapDialog(
            parent=win,
            editor=win.doc_editor,
            workpiece=selection[0],
        )
        dialog.present()
        return dialog

    dialog = run_on_main_thread(open_dialog)
    if dialog is None:
        logger.error("No part selected for the depth dialog")
        app.quit_idle()
        return

    # The preview is rendered from the part's image, which takes a
    # moment; the dialog shows a blank picture until it lands.
    time.sleep(1.5)

    logger.info("Taking screenshot: %s", TARGET)
    take_screenshot()

    run_on_main_thread(dialog.close)
    app.quit_idle()


main()
