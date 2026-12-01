"""
Shared scene staging for the screenshot scripts.

The documentation and website screenshots reuse the same main-window
scenes, so the staging lives here instead of being duplicated in every
script.
"""

import logging
import time

from gi.repository import GLib, Gtk
from utils import (
    load_project,
    restore_panel_states,
    run_on_main_thread,
    save_panel_states,
    set_window_size,
    show_bottom_tab,
    show_panel,
    wait_for_settled,
)

from rayforge.context import get_context
from rayforge.uiscript import win

logger = logging.getLogger(__name__)

BEE_PROJECT = "bee.ryp"

STANDARD_WINDOW_SIZE = (2400, 1650)

PANELS = ["toggle_bottom_panel"]


def set_action_state(action_name: str, state: bool) -> None:
    """Set a boolean window action to a fixed state."""

    def _set() -> None:
        action = win.action_manager.get_action(action_name)
        action.change_state(GLib.Variant.new_boolean(state))

    run_on_main_thread(_set)


def hide_laser_paths() -> None:
    """Hide the laser by switching the workflows' visibility off."""

    def _hide() -> None:
        for workflow in win.doc_editor.doc.workflows:
            workflow.set_visible(False)

    run_on_main_thread(_hide)
    logger.info("Hid the laser paths")


def _stock_bounds() -> tuple[float, float, float, float] | None:
    """The world-space bounds of the project's stock items."""
    stocks = win.doc_editor.doc.stock_items
    if not stocks:
        return None
    left = min(stock.pos[0] for stock in stocks)
    bottom = min(stock.pos[1] for stock in stocks)
    right = max(stock.pos[0] + stock.size[0] for stock in stocks)
    top = max(stock.pos[1] + stock.size[1] for stock in stocks)
    return left, bottom, right, top


def center_stock_in_bed() -> None:
    """Center the stock in the machine bed.

    The canvas frames the whole bed, so a stock placed at the machine
    origin sits off-center. The workpieces move along with the stock
    so they stay aligned with it.
    """

    def _center() -> None:
        machine = get_context().config.machine
        bounds = _stock_bounds()
        if machine is None or bounds is None:
            raise RuntimeError("No machine or stock to center")
        bed_w, bed_h = (float(extent) for extent in machine.axis_extents)
        left, bottom, right, top = bounds
        dx = (bed_w - (right - left)) / 2.0 - left
        dy = (bed_h - (top - bottom)) / 2.0 - bottom
        doc = win.doc_editor.doc
        for item in doc.stock_items + doc.content_items:
            x, y = item.pos
            item.pos = (x + dx, y + dy)

    run_on_main_thread(_center)
    logger.info("Centered the stock in the machine bed")


def select_workpiece() -> None:
    """Select the project's workpiece so the item properties show up."""

    def _select() -> None:
        workpieces = win.doc_editor.doc.all_workpieces
        if not workpieces:
            raise RuntimeError("The project has no workpiece")
        win.surface.select_items(workpieces[:1])

    run_on_main_thread(_select)
    logger.info("Selected the workpiece")


def center_stock_in_visible_canvas() -> None:
    """Pan the view so the stock centers in the uncovered canvas.

    The item properties panel floats above the right edge of the
    canvas, so the surface center is not the center of the visible
    canvas. Panning compensates for the covered strip.
    """

    def _center() -> None:
        surface = win.surface
        panel = win.item_revealer.get_ancestor(Gtk.ScrolledWindow)
        bounds = _stock_bounds()
        px_per_mm, _ = surface.get_view_scale()
        if panel is None or bounds is None or px_per_mm <= 0:
            return
        panel_x = panel.translate_coordinates(surface, 0, 0)[0]
        if panel_x <= 0:
            return
        left, _, right, _ = bounds
        center_x, _ = surface.view_transform.transform_point(
            ((left + right) / 2.0, 0.0)
        )
        delta_mm = (center_x - panel_x / 2.0) / px_per_mm
        surface.set_pan(surface.pan_x_mm + delta_mm, surface.pan_y_mm)
        logger.info(f"Panned the canvas by {delta_mm:.1f} mm")

    run_on_main_thread(_center)


def stage_standard_window(
    size: tuple[int, int] = STANDARD_WINDOW_SIZE,
) -> dict[str, bool] | None:
    """Stage the bee project in the standard main window.

    Loads the bee project, hides the no-go zones and the laser paths,
    selects the workpiece so its properties show up, and centers the
    stock in the part of the canvas the properties panel leaves
    uncovered.

    Returns the saved panel states to pass to
    ``restore_panel_states``, or None if the document did not settle.
    """
    set_window_size(win, *size)

    load_project(win, BEE_PROJECT)
    logger.info("Waiting for document to settle...")
    if not wait_for_settled(win, timeout=10):
        logger.error("Document did not settle in time")
        return None

    logger.info("Document settled, staging the standard scene")
    saved_states = save_panel_states(win, PANELS)
    show_panel(win, "toggle_bottom_panel", True)
    show_bottom_tab(win, "gcode")

    set_action_state("show_nogo_zones", False)
    hide_laser_paths()
    center_stock_in_bed()
    select_workpiece()
    if not wait_for_settled(win, timeout=10):
        logger.error("Document did not settle after staging the scene")
        restore_panel_states(win, saved_states)
        return None

    time.sleep(0.5)
    center_stock_in_visible_canvas()
    time.sleep(0.25)
    return saved_states
