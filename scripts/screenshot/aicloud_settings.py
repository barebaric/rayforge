"""Screenshot: App settings - AI Depth page.

Usage: pixi run screenshot addon:aicloud:settings
"""

import logging
import time

from utils import (
    open_app_settings,
    restore_config,
    take_screenshot,
)

from rayforge.uiscript import app, win

logger = logging.getLogger(__name__)

#: The addon registers its page under this name, so the settings window
#: can be sent straight to it instead of clicking through the sidebar.
ADDON_NAME = "aicloud"


@restore_config
def main():
    time.sleep(0.25)
    # open_app_settings already marshals the construction onto the main
    # thread and waits, so the dialog can be driven directly here. A
    # second hop through run_on_main_thread would block the idle it
    # queued, because this script itself runs on the main thread.
    dialog = open_app_settings(win, page="general")
    dialog.select_addon_page(ADDON_NAME)

    # The page reads the plan when it is mapped, so give that a moment
    # to land before capturing.
    time.sleep(1.5)

    take_screenshot()
    time.sleep(0.25)
    app.quit_idle()


main()
