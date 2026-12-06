"""
Screenshot: Import dialog, one per import format.

Usage: pixi run screenshot import-dialog:svg

Each format has its own target so the documentation can show what the
dialog offers for it: which layer sources it can choose from, and what
the layer list holds.
"""

import logging
import tempfile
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

from rayforge.core.vectorization_spec import LayerSource
from rayforge.uiscript import app, win

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent.parent
TESTS = ROOT / "tests"

TARGET = get_target("import-dialog:svg")

#: A nested box, so every format shows more than one layer's worth of
#: geometry and the preview is recognisable.
BOXES = [(10, 10, 90, 90), (25, 25, 75, 75), (40, 40, 60, 60)]


def _draw(context) -> None:
    context.set_source_rgb(0, 0, 0)
    context.set_line_width(1.5)
    for x1, y1, x2, y2 in BOXES:
        context.rectangle(x1, y1, x2 - x1, y2 - y1)
    context.stroke()


def _make_pdf(_tmp: Path) -> Path:
    import cairo

    path = Path(tempfile.mkdtemp(prefix="rayforge-pdf-")) / "drawing.pdf"
    surface = cairo.PDFSurface(str(path), 100, 100)
    _draw(cairo.Context(surface))
    surface.finish()
    return path


def _make_eps(_tmp: Path) -> Path:
    import cairo

    path = Path(tempfile.mkdtemp(prefix="rayforge-eps-")) / "drawing.eps"
    surface = cairo.PSSurface(str(path), 100, 100)
    _draw(cairo.Context(surface))
    surface.finish()
    return path


def _svg(_tmp: Path) -> Path:
    return TESTS / "image" / "svg" / "cnc-pocket.svg"


def _dxf(_tmp: Path) -> Path:
    return TESTS / "image" / "dxf" / "multi_layer.dxf"


def _lightburn(_tmp: Path) -> Path:
    return TESTS / "image" / "lightburn" / "assets" / "multi_layer.lbrn2"


def _png(_tmp: Path) -> Path:
    return TESTS / "image" / "png" / "color.png"


def _jpg(_tmp: Path) -> Path:
    return TESTS / "image" / "jpg" / "color.jpg"


def _bmp(_tmp: Path) -> Path:
    return TESTS / "image" / "bmp" / "img-24-bit-gray.bmp"


def _gcode(_tmp: Path) -> Path:
    return (
        TESTS
        / "doceditor"
        / "data"
        / "calibration_tests"
        / "focus_manual.gcode"
    )


#: Each target's file, and the MIME type it imports as.
SOURCES = {
    "svg": (_svg, "image/svg+xml"),
    "dxf": (_dxf, "image/vnd.dxf"),
    "lightburn": (_lightburn, "application/x-lightburn"),
    "pdf": (_make_pdf, "application/pdf"),
    "eps": (_make_eps, "application/postscript"),
    "png": (_png, "image/png"),
    "jpg": (_jpg, "image/jpeg"),
    "bmp": (_bmp, "image/bmp"),
    "gcode": (_gcode, "text/x-gcode"),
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
    maker, mime_type = SOURCES[fmt]
    file_path = maker(Path(tempfile.mkdtemp(prefix="rayforge-shot-")))
    logger.info(f"Importing {file_path} as {mime_type}")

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
