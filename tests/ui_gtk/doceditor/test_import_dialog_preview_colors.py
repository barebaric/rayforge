# flake8: noqa: E402
"""The preview outlines each part in the color of its source layer."""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from pathlib import Path

import pytest

from rayforge.core.import_spec import ImportSpec
from rayforge.core.source_asset import SourceAsset
from rayforge.core.source_asset_segment import SourceAssetSegment
from rayforge.core.vectorization_spec import PassthroughSpec
from rayforge.core.workpiece import WorkPiece
from rayforge.image import SVG_RENDERER
from rayforge.image.structures import ImportPayload, SourceLayerInfo
from rayforge.image.svg.importer import SvgImporter
from rayforge.ui_gtk.doceditor.import_dialog import ImportDialog

FEATURES = SvgImporter.features


def _payload(*layers: SourceLayerInfo) -> ImportPayload:
    source = SourceAsset(
        source_file=Path("preview.svg"),
        original_data=b"<svg/>",
        renderer=SVG_RENDERER,
    )
    return ImportPayload(source=source, items=[], source_layers=list(layers))


def _colors(*layers: SourceLayerInfo):
    return ImportDialog._layer_colors(_payload(*layers))


def _part(layer_id: str | None) -> WorkPiece:
    """A part whose source segment sits on *layer_id*."""
    segment = None
    if layer_id is not None:
        segment = SourceAssetSegment(
            source_asset_uid="asset",
            import_spec=ImportSpec(PassthroughSpec()),
            layer_id=layer_id,
        )
    return WorkPiece(name="Part", source_segment=segment)


@pytest.mark.ui
def test_a_layer_color_becomes_an_rgb_tuple():
    colors = _colors(SourceLayerInfo("cut", "Cut", color="#ff0000"))

    assert colors == {"cut": (1.0, 0.0, 0.0)}


@pytest.mark.ui
def test_a_layer_without_a_color_contributes_none():
    colors = _colors(SourceLayerInfo("plain", "Plain"))

    assert colors == {}


@pytest.mark.ui
def test_a_malformed_color_is_skipped():
    colors = _colors(SourceLayerInfo("bad", "Bad", color="not-a-color"))

    assert colors == {}


@pytest.mark.ui
def test_two_layers_keep_their_own_colors():
    colors = _colors(
        SourceLayerInfo("cut", "Cut", color="#00ff00"),
        SourceLayerInfo("engrave", "Engrave", color="#0000ff"),
    )

    assert colors == {
        "cut": (0.0, 1.0, 0.0),
        "engrave": (0.0, 0.0, 1.0),
    }


@pytest.mark.ui
def test_a_part_reports_the_layer_it_came_from():
    assert ImportDialog._layer_of(_part("cut")) == "cut"


@pytest.mark.ui
def test_a_part_without_a_segment_reports_no_layer():
    assert ImportDialog._layer_of(_part(None)) is None
