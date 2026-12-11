"""Turning a depth PNG into a document part.

The new part must land at exactly the same physical size as its source,
or an engraving would cover the wrong area of material. The tests assert
this rather than trusting it.
"""

from __future__ import annotations

import logging
from gettext import gettext as _
from pathlib import Path

from raygeo.geo import Geometry, Matrix

from rayforge.core.import_spec import ImportSpec
from rayforge.core.source_asset import SourceAsset
from rayforge.core.source_asset_segment import SourceAssetSegment
from rayforge.core.undo import ListItemCommand
from rayforge.core.vectorization_spec import PassthroughSpec
from rayforge.core.workpiece import WorkPiece
from rayforge.image.png.renderer import PNG_RENDERER

logger = logging.getLogger(__name__)

#: Space between the original part and its depth map, as a fraction of
#: the part's width, with a floor so small parts stay distinguishable.
GAP_FRACTION = 0.05
MIN_GAP_MM = 2.0


def _unit_rect() -> Geometry:
    """The normalized 1x1 boundary a raster part renders into."""
    rect = Geometry()
    rect.move_to(0, 0)
    rect.line_to(1, 0)
    rect.line_to(1, 1)
    rect.line_to(0, 1)
    rect.close_path()
    return rect


def build_depth_part(
    png: bytes,
    source_name: str,
    width_mm: float,
    height_mm: float,
) -> tuple[WorkPiece, SourceAsset]:
    """Builds an unplaced workpiece and its asset from a depth PNG.

    Both are returned because ``WorkPiece.source`` resolves through the
    document registry: while the part is still detached it has no
    source, so the caller must add the asset itself.

    The geometry is a plain unit rectangle: the image is what gets
    rasterised, so tracing an outline would be wrong here. The part's
    matrix carries the mm extent, the same way the import assembler
    builds every other part — ``natural_size`` alone is metadata, and a
    part whose transform is left at identity measures 1x1mm on the
    canvas.
    """
    asset = SourceAsset(
        source_file=Path(f"{source_name}.png"),
        original_data=png,
        renderer=PNG_RENDERER,
        width_mm=width_mm,
        height_mm=height_mm,
    )

    segment = SourceAssetSegment(
        source_asset_uid=asset.uid,
        pristine_geometry=_unit_rect(),
        normalization_matrix=Matrix.scale(width_mm, height_mm),
        import_spec=ImportSpec(PassthroughSpec()),
    )

    workpiece = WorkPiece(name=source_name, source_segment=segment)
    workpiece.matrix = Matrix.scale(width_mm, height_mm)
    workpiece.natural_width_mm = width_mm
    workpiece.natural_height_mm = height_mm
    return workpiece, asset


def create_depth_workpiece(
    png: bytes,
    source_name: str,
    width_mm: float,
    height_mm: float,
) -> WorkPiece:
    """Builds an unplaced workpiece from a depth PNG."""
    workpiece, _asset = build_depth_part(png, source_name, width_mm, height_mm)
    return workpiece


def insert_depth_part(
    editor,
    png: bytes,
    source_workpiece: WorkPiece,
    name: str | None = None,
) -> WorkPiece:
    """Adds the depth map to the document beside ``source_workpiece``.

    One undo step covers both the asset and the part. The asset is added
    first and removed last, so the part always has a source while it is
    in the document.
    """
    # ``size`` is the part's world-space extent in mm — what the user
    # sees on the canvas. ``natural_size`` is the size the content was
    # authored at, which imported images leave at zero: they carry
    # their physical size in the transformation matrix instead.
    width_mm, height_mm = source_workpiece.size
    if width_mm < 1e-6 or height_mm < 1e-6:
        raise ValueError(_("The source part has no size yet"))
    display_name = name or _("%s (depth)") % source_workpiece.name

    workpiece, asset = build_depth_part(
        png, source_name=display_name, width_mm=width_mm, height_mm=height_mm
    )

    source_x, source_y = source_workpiece.pos
    gap_mm = max(MIN_GAP_MM, width_mm * GAP_FRACTION)
    workpiece.pos = (source_x + width_mm + gap_mm, source_y)

    with editor.history_manager.transaction(_("Add Depth Map")) as transaction:
        transaction.execute(
            ListItemCommand(
                owner_obj=editor.doc,
                item=asset,
                undo_command="remove_asset",
                redo_command="add_asset",
                name=_("Add Depth Map"),
            )
        )
        transaction.execute(
            ListItemCommand(
                owner_obj=editor.doc,
                item=workpiece,
                undo_command="remove_child",
                redo_command="add_child",
                name=_("Add Depth Map"),
            )
        )

    logger.info(
        "Added depth part %r at %.1fmm x %.1fmm",
        workpiece.name,
        width_mm,
        height_mm,
    )
    return workpiece
