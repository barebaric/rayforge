"""
Frontend entry point for sketcher addon.

Registers UI widgets with the main application.
"""

import logging

from rayforge.core.hooks import hookimpl

logger = logging.getLogger(__name__)

ADDON_NAME = "sketcher"


@hookimpl
def register_commands(command_registry):
    """Register SketchCmd with the command registry."""
    from .ui_gtk.sketch_cmd import SketchCmd

    command_registry.register("sketch", SketchCmd, ADDON_NAME)


@hookimpl
def main_window_ready(main_window):
    """Set up sketch studio and mode command when main window is ready."""
    from .ui_gtk import setup_sketch_page

    setup_sketch_page(main_window)


@hookimpl
def register_unloads(unload_registry):
    """Ask to be told when the addon is unloaded."""
    unload_registry.register(ADDON_NAME, _teardown)


def _teardown():
    """Clean up sketch studio when the addon is disabled."""
    logger.info("Addon disabled, tearing down sketch page")
    from .ui_gtk import teardown_sketch_page

    teardown_sketch_page()
