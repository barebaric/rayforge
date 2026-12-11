"""
Screenshot: The Ask Rayforge assistant in the bottom panel.

Usage: pixi run screenshot addon:cloud:assistant
"""

import logging
import time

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

TARGET = get_target("addon:cloud:assistant")


@restore_config
def main():
    set_window_size(win, 1400, 1000)
    if not wait_for_settled(win, timeout=10):
        logger.error("Window did not settle in time")
        app.quit_idle()
        return

    def show_assistant():
        shown = win.show_bottom_panel_item("assistant")
        full_height = win.vertical_paned.get_height()
        win.vertical_paned.set_position(full_height - 360)
        return shown

    if not run_on_main_thread(show_assistant):
        logger.error("The assistant panel is not available")
        app.quit_idle()
        return

    time.sleep(1.0)

    logger.info("Taking screenshot: %s", TARGET)
    take_screenshot()
    app.quit_idle()


main()
