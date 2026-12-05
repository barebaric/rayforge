# flake8: noqa: E402
"""The preview outlines each part in the color of its source layer."""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

import pytest

from rayforge.doceditor.editor import DocEditor
from rayforge.image.structures import ImportPayload, SourceLayerInfo
from rayforge.image.svg.importer import SvgImporter
from rayforge.ui_gtk.doceditor.import_dialog import ImportDialog

FEATURES = SvgImporter.features

SVG = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<svg xmlns="http://www.w3.org/2000/svg" '
    'width="100mm" height="100mm" viewBox="0 0 100 100">'
    '<g id="g1"><rect x="0" y="0" width="10" height="10"/></g>'
    '<g id="g2"><rect x="90" y="90" width="10" height="10"/></g>'
    "</svg>"
)


@pytest.fixture
def editor(ui_context_initializer, ui_task_mgr):
    editor = DocEditor(
        task_manager=ui_task_mgr, context=ui_context_initializer
    )
    yield editor
    editor.cleanup()


def _payload(*layers: SourceLayerInfo) -> ImportPayload:
    return ImportPayload(
        source=None,  # type: ignore[arg-type]
        items=[],
        source_layers=list(layers),
    )


def _layer_colors(*layers: SourceLayerInfo):
    dialog = ImportDialog.__new__(ImportDialog)
    return dialog._layer_colors(_payload(*layers))


@pytest.mark.ui
def test_a_layer_color_becomes_an_rgb_tuple():
    colors = _layer_colors(SourceLayerInfo("cut", "Cut", color="#ff0000"))

    assert colors == {"cut": (1.0, 0.0, 0.0)}


@pytest.mark.ui
def test_a_layer_without_a_color_contributes_none():
    colors = _layer_colors(SourceLayerInfo("plain", "Plain"))

    assert colors == {}


@pytest.mark.ui
def test_a_malformed_color_is_skipped():
    colors = _layer_colors(SourceLayerInfo("bad", "Bad", color="not-a-color"))

    assert colors == {}


@pytest.mark.ui
def test_two_layers_keep_their_own_colors():
    colors = _layer_colors(
        SourceLayerInfo("cut", "Cut", color="#00ff00"),
        SourceLayerInfo("engrave", "Engrave", color="#0000ff"),
    )

    assert colors == {
        "cut": (0.0, 1.0, 0.0),
        "engrave": (0.0, 0.0, 1.0),
    }
