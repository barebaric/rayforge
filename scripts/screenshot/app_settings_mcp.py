"""
Screenshot: App settings - MCP Server page.

Usage: pixi run screenshot app-settings:mcp
"""

import logging
import time

from utils import (
    open_app_settings,
    restore_config,
    run_on_main_thread,
    take_screenshot,
)

from rayforge.uiscript import app, win

logger = logging.getLogger(__name__)
PAGE = "mcp"
ADDON = "mcp"


def _enable_mcp():
    from rayforge.context import get_context

    get_context().addon_mgr.enable_addon(ADDON)


def _show_mcp_page(dialog):
    if not dialog.select_addon_page(ADDON):
        logger.warning("The MCP Server settings page is not registered")


@restore_config
def main():
    time.sleep(0.25)
    run_on_main_thread(_enable_mcp)
    dialog = open_app_settings(win, PAGE)
    run_on_main_thread(lambda: _show_mcp_page(dialog))
    time.sleep(0.25)
    take_screenshot()
    time.sleep(0.25)
    app.quit_idle()


main()
