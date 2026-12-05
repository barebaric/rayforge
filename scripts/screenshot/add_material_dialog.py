"""Screenshot: Add New Material dialog.

Usage: pixi run screenshot app-settings:materials:add
"""

import logging
import time

from utils import (
    restore_config,
    run_on_main_thread,
    set_window_size,
    take_screenshot,
    wait_for_settled,
)

from rayforge.uiscript import app, win

logger = logging.getLogger(__name__)


@restore_config
def main():
    set_window_size(win, 1200, 900)

    logger.info("Waiting for document to settle...")
    if not wait_for_settled(win, timeout=10):
        logger.error("Document did not settle in time")
        app.quit_idle()
        return

    from rayforge.ui_gtk.doceditor.add_material_dialog import (
        AddMaterialDialog,
    )

    def open_dialog():
        dialog = AddMaterialDialog()
        dialog.present(win)
        return dialog

    dialog = run_on_main_thread(open_dialog)

    time.sleep(1.0)

    logger.info("Taking screenshot: app-settings-materials-add.webp")
    take_screenshot()

    time.sleep(0.25)

    def close_dialog():
        dialog.close()

    run_on_main_thread(close_dialog)
    app.quit_idle()


main()
