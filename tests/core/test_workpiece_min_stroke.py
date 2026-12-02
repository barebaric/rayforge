"""Tests for rendering thin vector strokes at display resolutions."""

from pathlib import Path
from typing import cast

import numpy as np
import pytest

from rayforge.core.doc import Doc
from rayforge.core.vectorization_spec import LayerImportMode, PassthroughSpec
from rayforge.core.workpiece import WorkPiece
from rayforge.image import import_file

SVG = b"""<svg width="100mm" height="100mm" viewBox="0 0 100 100"
     xmlns="http://www.w3.org/2000/svg">
  <path d="M 10 10 L 90 10 L 90 90 L 10 90 Z"
        fill="none" stroke="black" stroke-width="0.2"/>
</svg>"""


@pytest.fixture
def workpiece(tmp_path: Path) -> WorkPiece:
    path = tmp_path / "thin.svg"
    path.write_bytes(SVG)
    payload = import_file(
        path,
        vectorization_spec=PassthroughSpec(
            layer_import_mode=LayerImportMode.FLATTEN
        ),
    )
    assert payload is not None
    wp = cast(WorkPiece, payload.items[0])
    doc = Doc()
    doc.add_asset(payload.source)
    doc.add_child(wp)
    return wp


def _alpha_sum(surface) -> int:
    surface.flush()
    data = np.frombuffer(surface.get_data(), dtype=np.uint8)
    return int(data[3::4].astype(int).sum())


def test_min_stroke_px_keeps_hairlines_visible(workpiece):
    plain = workpiece.render_to_pixels(80, 80)
    clamped = workpiece.render_to_pixels(80, 80, min_stroke_px=1.0)

    assert plain is not None and clamped is not None
    assert _alpha_sum(clamped) > _alpha_sum(plain) * 2


def test_min_stroke_px_does_not_affect_the_default_render(workpiece):
    plain = workpiece.render_to_pixels(80, 80)
    default = workpiece.render_to_pixels(80, 80, min_stroke_px=0.0)

    assert plain is not None and default is not None
    assert _alpha_sum(default) == _alpha_sum(plain)
