"""Extracting the pixels to send to the depth service.

The service works on a photograph, so what is sent is the part's image
*with its existing edits applied* — an Invert or Adjust from the Image
Editing addon must be honoured, otherwise the user's correction is lost
before the depth estimation.
"""

from __future__ import annotations

import logging
from io import BytesIO

from rayforge.core.workpiece import WorkPiece

logger = logging.getLogger(__name__)

#: Cap the pixels sent upstream. The service renders at 1024 px anyway,
#: so sending more only wastes bandwidth and the daily pixel quota.
MAX_SOURCE_EDGE_PX = 2048


def _target_size(width_mm: float, height_mm: float) -> tuple[int, int]:
    """Picks a pixel size that preserves the aspect ratio."""
    if width_mm <= 0.0 or height_mm <= 0.0:
        return MAX_SOURCE_EDGE_PX, MAX_SOURCE_EDGE_PX
    scale = MAX_SOURCE_EDGE_PX / max(width_mm, height_mm)
    return max(1, round(width_mm * scale)), max(1, round(height_mm * scale))


def workpiece_to_png(workpiece: WorkPiece) -> bytes:
    """Renders the part, edited, as a PNG for upload."""
    width_mm, height_mm = workpiece.natural_size
    width_px, height_px = _target_size(width_mm, height_mm)

    image = workpiece.get_processed_image(width_px, height_px)
    if image is None:
        raise ValueError(
            f"Could not render {workpiece.name!r} for depth estimation"
        )

    # pyvips writes to a memory buffer; PNG keeps it lossless so the
    # depth model sees exactly the pixels the user sees.
    data = image.write_to_buffer(".png")
    if not data:
        raise ValueError(f"Empty render for {workpiece.name!r}")

    logger.debug(
        "Sending %r as %dx%d px (%d bytes)",
        workpiece.name,
        width_px,
        height_px,
        len(data),
    )
    return bytes(data)


def preview_texture_bytes(png: bytes, max_edge: int = 320) -> bytes:
    """Downscales a PNG for display in the dialog."""
    from PIL import Image

    with Image.open(BytesIO(png)) as image:
        image = image.convert("RGB")
        ratio = max_edge / max(image.size)
        if ratio < 1.0:
            size = (
                max(1, round(image.width * ratio)),
                max(1, round(image.height * ratio)),
            )
            image = image.resize(size, Image.Resampling.LANCZOS)
        buffer = BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()
