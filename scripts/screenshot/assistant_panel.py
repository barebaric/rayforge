"""
Screenshot: The Ask Rayforge assistant in the bottom panel.

Usage: pixi run screenshot addon:cloud:assistant
"""

import logging
import time
from datetime import datetime
from types import SimpleNamespace

from utils import (
    get_target,
    restore_config,
    run_on_main_thread,
    set_window_size,
    take_screenshot,
    wait_for_settled,
)

from rayforge.context import get_context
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
        get_context().addon_mgr.enable_addon("raycloud")
        shown = win.show_bottom_panel_item("assistant")
        full_height = win.vertical_paned.get_height()
        win.vertical_paned.set_position(full_height - 420)

        item = win.bottom_panel.dock_layout.get_item("assistant")
        panel = item.widget if item is not None else None
        if panel is not None:
            question = "How do I change the color of my laser operations?"
            answer = (
                "Open **Machine Settings → Heads** and choose the color "
                "for the operation. The layer list and the canvas use "
                "that color as soon as you close the dialog.\n\n"
                "You can also change the default colors under "
                "**Settings → Appearance → Operation Colors**."
            )
            panel._sent_at = datetime.now()
            bubble, body, _label = panel._bubble("user", question)
            panel._add_footer(bubble, body, panel._sent_at)
            panel._ensure_answer_bubble()
            panel._append_reasoning(
                "The color can be set per head and as a default."
            )
            panel._on_answer(
                (
                    answer,
                    SimpleNamespace(
                        resource=lambda _name: SimpleNamespace(
                            used=1, limit=20
                        )
                    ),
                )
            )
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
