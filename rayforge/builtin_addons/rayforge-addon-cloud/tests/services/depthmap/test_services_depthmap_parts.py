"""Tests for depth-map part creation.

The size of the new part is the highest-risk detail in the addon: a
wrong value silently engraves the wrong area of material and only shows
up after a job has run.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image
from raycloud.services.depthmap.parts import (
    build_depth_part,
    create_depth_workpiece,
    insert_depth_part,
)
from raygeo.geo import Geometry, Matrix

from rayforge.core.doc import Doc
from rayforge.core.import_spec import ImportSpec
from rayforge.core.source_asset import SourceAsset
from rayforge.core.source_asset_segment import SourceAssetSegment
from rayforge.core.undo import HistoryManager
from rayforge.core.vectorization_spec import PassthroughSpec
from rayforge.core.workpiece import WorkPiece
from rayforge.image.png.renderer import PNG_RENDERER


def _png(size=(64, 48), level=128) -> bytes:
    buffer = BytesIO()
    Image.new("L", size, level).save(buffer, format="PNG")
    return buffer.getvalue()


def _rect() -> Geometry:
    rect = Geometry()
    rect.move_to(0, 0)
    rect.line_to(1, 0)
    rect.line_to(1, 1)
    rect.line_to(0, 1)
    rect.close_path()
    return rect


def _source_part(doc: Doc, width_mm: float, height_mm: float) -> WorkPiece:
    """A document part with a raster source, like an imported photo.

    Sized the way the import assembler sizes every part: the mm extent
    lives in the world matrix, and ``natural_size`` repeats it.
    """
    asset = SourceAsset(
        source_file=Path("photo.png"),
        original_data=_png(),
        renderer=PNG_RENDERER,
        width_mm=width_mm,
        height_mm=height_mm,
    )
    doc.add_asset(asset)

    segment = SourceAssetSegment(
        source_asset_uid=asset.uid,
        pristine_geometry=_rect(),
        normalization_matrix=Matrix.scale(width_mm, height_mm),
        import_spec=ImportSpec(PassthroughSpec()),
    )
    workpiece = WorkPiece(name="photo", source_segment=segment)
    workpiece.matrix = Matrix.scale(width_mm, height_mm)
    workpiece.natural_width_mm = width_mm
    workpiece.natural_height_mm = height_mm
    doc.add_workpiece(workpiece)
    return workpiece


def test_workpiece_matches_the_source_size():
    workpiece = create_depth_workpiece(
        _png(), source_name="depth", width_mm=80.0, height_mm=60.0
    )
    assert workpiece.natural_size == (80.0, 60.0)


def test_workpiece_carries_the_png_bytes():
    """The asset holds the bytes; a detached part has no ``source``."""
    png = _png()
    _workpiece, asset = build_depth_part(
        png, source_name="depth", width_mm=10.0, height_mm=10.0
    )
    assert asset.original_data == png


def test_workpiece_has_a_renderable_boundary():
    workpiece = create_depth_workpiece(
        _png(), source_name="depth", width_mm=20.0, height_mm=15.0
    )
    boundaries = workpiece.boundaries
    assert boundaries is not None
    assert not boundaries.is_empty()


def test_depth_workpiece_renders_once_in_the_document():
    """A raster part only resolves a render context inside a document."""
    doc = Doc()
    workpiece, asset = build_depth_part(
        _png(), source_name="depth", width_mm=30.0, height_mm=24.0
    )
    doc.add_asset(asset)
    doc.add_workpiece(workpiece)

    image = workpiece.get_processed_image(32, 32)
    assert image is not None
    assert image.width == 32


def test_insert_places_the_part_beside_the_source():
    doc = Doc()
    source = _source_part(doc, 50.0, 40.0)
    source.pos = (10.0, 20.0)

    editor = _FakeEditor(doc)
    depth = insert_depth_part(editor, _png(), source)

    # Placed clear of the original, on the same baseline.
    assert depth.pos[0] >= source.pos[0] + 50.0
    assert depth.pos[1] == pytest.approx(source.pos[1])


def test_insert_keeps_the_source_size():
    doc = Doc()
    source = _source_part(doc, 50.0, 40.0)
    insert_depth_part(_FakeEditor(doc), _png(), source)
    assert source.natural_size == (50.0, 40.0)


def test_insert_matches_the_source_footprint():
    """The depth map must cover exactly the source's area."""
    doc = Doc()
    source = _source_part(doc, 75.0, 55.0)
    depth = insert_depth_part(_FakeEditor(doc), _png(), source)

    assert depth.natural_size == pytest.approx((75.0, 55.0))
    assert depth.size == pytest.approx((75.0, 55.0))


def test_insert_matches_an_imported_part_whose_natural_size_is_zero():
    """A real import carries its size in the transform, not natural_size.

    The assembler leaves ``natural_size`` at zero for image content
    whose physical size lives in the world matrix; the depth map must
    still come out at the size the user sees on the canvas, not at the
    1x1mm zero fallback.
    """
    doc = Doc()
    source = _source_part(doc, 75.0, 55.0)
    source.natural_width_mm = 0.0
    source.natural_height_mm = 0.0

    depth = insert_depth_part(_FakeEditor(doc), _png(), source)

    assert depth.size == pytest.approx((75.0, 55.0))
    assert depth.natural_size == pytest.approx((75.0, 55.0))
    assert depth.pos[0] >= source.pos[0] + 75.0


def test_insert_adds_asset_and_part_to_the_document():
    doc = Doc()
    source = _source_part(doc, 20.0, 20.0)
    assets_before = len(doc.assets)

    depth = insert_depth_part(_FakeEditor(doc), _png(), source)

    assert depth in doc.all_workpieces
    assert len(doc.assets) == assets_before + 1


def test_insert_is_undoable_as_one_step():
    doc = Doc()
    source = _source_part(doc, 20.0, 20.0)
    editor = _FakeEditor(doc)
    parts_before = len(doc.all_workpieces)

    insert_depth_part(editor, _png(), source)
    editor.history_manager.undo()

    assert len(doc.all_workpieces) == parts_before


class _FakeEditor:
    """Just enough of DocEditor for the insertion path."""

    def __init__(self, doc: Doc):
        self.doc = doc
        self.history_manager = HistoryManager()
