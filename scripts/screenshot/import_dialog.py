"""
Screenshot: Import dialog, one per import format.

Usage: pixi run screenshot import-dialog:svg

Each format has its own target so the documentation can show what the
dialog offers for it: which layer sources it can choose from, and what
the layer list holds.
"""

import logging
import time
from pathlib import Path

from utils import (
    get_target,
    restore_config,
    run_on_main_thread,
    set_window_size,
    take_screenshot,
    wait_for_settled,
)

from rayforge.context import get_context
from rayforge.core.vectorization_spec import LayerSource
from rayforge.uiscript import app, win

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent.parent
TESTS = ROOT / "tests"

TARGET = get_target("import-dialog:svg")

#: Each target's file, and the MIME type it imports as.
SOURCES = {
    "svg": (TESTS / "image" / "svg" / "butterfly.svg", "image/svg+xml"),
    "svg-layers": (
        TESTS / "image" / "svg" / "twolayer.svg",
        "image/svg+xml",
    ),
    "dxf": (TESTS / "image" / "dxf" / "nested_boxes.dxf", "image/vnd.dxf"),
    "lightburn": (
        TESTS / "image" / "lightburn" / "assets" / "two_layer_part.lbrn2",
        "application/x-lightburn",
    ),
    "pdf": (
        TESTS / "image" / "pdf" / "assets" / "two_layers.pdf",
        "application/pdf",
    ),
    "eps": (
        TESTS / "image" / "eps" / "assets" / "nested_boxes.eps",
        "application/postscript",
    ),
    "png": (TESTS / "image" / "png" / "color.png", "image/png"),
    "jpg": (TESTS / "image" / "jpg" / "color.jpg", "image/jpeg"),
    "bmp": (TESTS / "image" / "bmp" / "color.bmp", "image/bmp"),
    "gcode": (TESTS / "image" / "gcode" / "part.gcode", "text/x-gcode"),
    "hpgl": (
        TESTS / "image" / "hpgl" / "assets" / "two-pens.hpgl",
        "application/vnd.hp-hpgl",
    ),
    "coreldraw": (
        TESTS / "image" / "coreldraw" / "assets" / "drawing.cdr",
        "application/vnd.corel-draw",
    ),
}

#: The layer source a target opens with, where the default is not the
#: one worth showing. A remembered choice wins over the dialog's own
#: heuristics, so setting it before the dialog opens picks it.
LAYER_SOURCES = {
    "svg-layers": LayerSource.LAYERS,
}


@restore_config
def main():
    set_window_size(win, 1400, 1000)

    logger.info("Waiting for document to settle...")
    if not wait_for_settled(win, timeout=10):
        logger.error("Document did not settle in time")
        app.quit_idle()
        return

    fmt = TARGET.split(":", 1)[1]
    file_path, mime_type = SOURCES[fmt]
    logger.info(f"Importing {file_path} as {mime_type}")

    layer_source = LAYER_SOURCES.get(fmt)
    if layer_source is not None:
        get_context().config.set_import_layer_source(layer_source)

    from rayforge.ui_gtk.doceditor.import_dialog import ImportDialog

    def open_import_dialog():
        importer_cls, features = win.doc_editor.file.get_importer_info(
            file_path, mime_type
        )
        layer_sources = (
            importer_cls.layer_sources
            if importer_cls is not None
            else (LayerSource.FLAT,)
        )
        dialog = ImportDialog(
            parent=win,
            editor=win.doc_editor,
            file_path=file_path,
            mime_type=mime_type,
            features=features,
            layer_sources=layer_sources,
        )
        dialog.set_default_size(1100, 800)
        dialog.present()
        return dialog

    dialog = run_on_main_thread(open_import_dialog)

    time.sleep(1.5)

    logger.info(f"Taking screenshot for {TARGET}")
    take_screenshot()

    time.sleep(0.25)

    def close_dialog():
        dialog.close()

    run_on_main_thread(close_dialog)
    app.quit_idle()


main()
