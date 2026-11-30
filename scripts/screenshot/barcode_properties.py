"""Screenshot: Barcode properties group and a Code 128 symbol.

Usage: pixi run screenshot addon:barcodes
"""

import importlib
import logging
import time

from raygeo.barcode import Symbology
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

TARGET = get_target("addon:barcodes")

BARCODE_WIDTH_PX = 210


def _addon_module(name: str):
    """Import a module from the addon manager's runtime package."""
    return importlib.import_module(f"rayforge_addons.barcodes.barcodes.{name}")


def _assign_to_steps(editor, workpiece):
    """Extend the steps' part selection with the new barcode.

    Steps now select their parts explicitly; without this, an operation
    that existed before the barcode was added would skip it.
    """
    for workflow in editor.doc.workflows:
        for step in workflow.steps:
            if step.needs_workpieces:
                step.set_workpiece_uids(
                    list(step.workpiece_uids) + [workpiece.uid]
                )


def _add_sample_barcode(commands):
    editor = win.doc_editor
    workpiece = commands.add_barcode(editor, commands.default_position(editor))

    def _set(setting, value):
        commands.set_barcode_setting(
            editor, workpiece.get_geometry_provider(), setting, value
        )

    _set("symbology", Symbology.CODE128)
    _set("content", "SN-0042")
    _set("show_text", True)
    _set("module_mm", 0.5)
    _set("bar_height_mm", 18.0)
    commands.rename_barcode_asset(
        editor, workpiece.get_geometry_provider(), "Serial label"
    )
    _assign_to_steps(editor, workpiece)

    win.surface.update_from_doc()
    win.surface.select_items([workpiece])
    return workpiece


def _center_on_workpiece(workpiece):
    """Center the barcode in the canvas area left of the properties
    panel, at the documented size, so the panel does not cover it."""
    surface = win.surface
    panel = win._right_pane
    box = workpiece.bbox
    center_x = box[0] + box[2] / 2.0
    center_y = box[1] + box[3] / 2.0

    left = surface.view_transform.transform_point(box[0], center_y)
    right = surface.view_transform.transform_point(box[0] + box[2], center_y)
    width_px = abs(right[0] - left[0])
    if width_px > 0:
        surface.set_zoom(surface.zoom_level * BARCODE_WIDTH_PX / width_px)

    surface_x, surface_y = surface.translate_coordinates(win, 0, 0)
    panel_x, _ = panel.translate_coordinates(win, 0, 0)
    visible_right = (
        panel_x if panel.get_width() > 0 else (surface_x + surface.get_width())
    )
    target_x = surface_x + (visible_right - surface_x) / 2.0
    target_y = surface_y + surface.get_height() / 2.0

    for _pass in range(2):
        pos = surface.view_transform.transform_point(center_x, center_y)
        dx = (target_x - surface_x) - pos[0]
        dy = (target_y - surface_y) - pos[1]
        scale_x, scale_y = surface.get_view_scale()
        surface.set_pan(
            surface.pan_x_mm - dx / scale_x,
            surface.pan_y_mm + dy / scale_y,
        )


def _prepare_view():
    """Collapse the transform card and scroll to the Barcode group."""
    win.item_props_widget._main_expander.set_expanded(False)
    adjustment = win._right_pane.get_vadjustment()
    adjustment.set_value(adjustment.get_upper() - adjustment.get_page_size())
    for toast in list(win._active_toasts):
        toast.dismiss()


@restore_config
def main():
    set_window_size(win, 1400, 1000)

    context = get_context()
    _ = context.addon_mgr
    if "barcodes" not in context.addon_mgr.loaded_addons:
        logger.error("The barcodes addon is not loaded")
        app.quit_idle()
        return

    commands = _addon_module("commands")
    workpiece = run_on_main_thread(lambda: _add_sample_barcode(commands))

    if not wait_for_settled(win, timeout=15):
        logger.error("Document did not settle in time")
        app.quit_idle()
        return

    run_on_main_thread(_prepare_view)
    run_on_main_thread(lambda: _center_on_workpiece(workpiece))
    time.sleep(1.0)
    logger.info("Taking screenshot: %s", TARGET)
    take_screenshot()
    app.quit_idle()


main()
