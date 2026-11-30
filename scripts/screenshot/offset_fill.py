"""
Screenshot: Offset Fill operation in the main window.

Usage: pixi run screenshot operations:offset-fill
"""

import logging
import time

from utils import (
    clear_window_subtitle,
    load_project,
    restore_config,
    set_window_size,
    take_workpiece_closeup,
    wait_for_settled,
)

from rayforge.uiscript import app, win

logger = logging.getLogger(__name__)


@restore_config
def main():
    set_window_size(win, 2400, 1650)

    load_project(win, "offset-fill.ryp")
    logger.info("Waiting for document to settle...")
    if not wait_for_settled(win, timeout=30):
        logger.error("Document did not settle in time")
        app.quit_idle()
        return

    logger.info("Document settled")

    clear_window_subtitle(win)
    time.sleep(0.25)

    logger.info("Taking close-up screenshot: operations-offset-fill.webp")
    take_workpiece_closeup(win)

    time.sleep(0.25)
    app.quit_idle()


main()
