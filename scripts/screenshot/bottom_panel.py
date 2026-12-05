"""
Screenshot: Bottom panel dock tabs (cropped to just the panel).

Usage: pixi run screenshot bottom-panel
       pixi run screenshot bottom-panel:console
       pixi run screenshot bottom-panel:shop-mode
"""

import logging
import time

from utils import (
    get_target,
    load_project,
    restore_config,
    restore_panel_states,
    run_on_main_thread,
    save_panel_states,
    set_window_size,
    show_bottom_tab,
    show_panel,
    take_cropped_screenshot,
    wait_for_settled,
)

from rayforge.context import get_context
from rayforge.uiscript import app, win

logger = logging.getLogger(__name__)

PANEL_HEIGHT = 280
SHOP_PANEL_HEIGHT = 480
MARGIN = 10
STATUS_BAR_HEIGHT = 60
PANELS = ["toggle_bottom_panel"]

TAB_CONFIG = {
    "console": {"project": "contour.ryp"},
    "shop-mode": {"project": "contour.ryp"},
}

CONSOLE_LOG = (
    ("$H", "USER_COMMAND"),
    ("ok", None),
    ("G0 X20 Y20 F3000", "USER_COMMAND"),
    ("ok", None),
    ("M3 S800", "USER_COMMAND"),
    ("ok", None),
    ("G1 X80 Y20 F1200", "USER_COMMAND"),
    ("G1 X80 Y60", "USER_COMMAND"),
    ("ok", None),
    ("M5", "USER_COMMAND"),
    ("ok", None),
)


def _seed_console_output():
    """Replace the live connection log with a deterministic exchange.

    Startup log lines carry timestamps, which would otherwise make the
    screenshot differ on every run and leave the panel looking empty.
    """
    console = win.bottom_panel.console
    console.terminal.get_buffer().set_text("")
    for message, category in CONSOLE_LOG:
        console.append_to_terminal(message, category)


def get_tab_name(target: str) -> str:
    parts = target.split(":")
    if len(parts) > 1:
        return parts[1]
    return "console"


@restore_config
def main():
    target = get_target("bottom-panel:console")
    tab_name = get_tab_name(target)
    shop_mode = tab_name == "shop-mode"
    if shop_mode:
        tab_name = "console"
    config = TAB_CONFIG.get(tab_name, TAB_CONFIG["console"])

    set_window_size(win, 1400, 900)

    load_project(win, config["project"])
    logger.info("Waiting for document to settle...")
    if not wait_for_settled(win, timeout=10):
        logger.error("Document did not settle in time")
        app.quit_idle()
        return

    logger.info("Document settled, showing bottom panel")

    saved_states = save_panel_states(win, PANELS)
    show_panel(win, "toggle_bottom_panel", True)
    show_bottom_tab(win, tab_name)
    run_on_main_thread(_seed_console_output)

    panel_height = PANEL_HEIGHT
    if shop_mode:
        # Enable the touch surface and seed a position so the shot
        # shows numbers instead of the offline placeholder. The
        # shop-mode panels need more room than the regular rows.
        panel_height = SHOP_PANEL_HEIGHT

        def enable_shop_mode():
            machine = get_context().config.machine
            get_context().config.set_shop_mode(True)
            win.bottom_panel.set_size_request(-1, panel_height)
            if machine is not None:
                machine.device_state.machine_pos = (120.0, 80.0, 0.0)
                machine.state_changed.send(machine, state=machine.device_state)

        run_on_main_thread(enable_shop_mode)

    time.sleep(0.5)

    window_height = run_on_main_thread(lambda: win.get_height())
    panel_x = run_on_main_thread(
        lambda: win.bottom_panel.translate_coordinates(win, 0, 0)[0]
    )
    crop_from_top = window_height - panel_height - MARGIN - STATUS_BAR_HEIGHT

    logger.info(
        f"Taking cropped screenshot of '{tab_name}' tab "
        f"(window height={window_height}, crop_top={crop_from_top}, "
        f"panel_x={panel_x})"
    )
    take_cropped_screenshot(
        from_top=crop_from_top,
        from_left=panel_x,
    )

    restore_panel_states(win, saved_states)

    time.sleep(0.25)
    app.quit_idle()


main()
