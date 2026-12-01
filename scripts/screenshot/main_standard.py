"""
Screenshot: Main window in standard mode.

Usage: pixi run screenshot main
"""

import logging
import time

from scenes import stage_standard_window
from utils import (
    clear_window_subtitle,
    restore_config,
    restore_panel_states,
    take_screenshot,
)

from rayforge.uiscript import app, win

logger = logging.getLogger(__name__)


@restore_config
def main():
    saved_states = stage_standard_window()
    if saved_states is None:
        app.quit_idle()
        return

    clear_window_subtitle(win)
    logger.info("Taking screenshot: main-standard.webp")
    take_screenshot()

    restore_panel_states(win, saved_states)

    time.sleep(0.25)
    app.quit_idle()


main()
