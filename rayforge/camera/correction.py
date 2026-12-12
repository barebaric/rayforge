"""Content-preserving lens correction.

Correcting a wide-angle frame with the calibrated camera matrix as the
output matrix magnifies the image: the corrected frame keeps its size,
so content near the frame border is pushed out of it and lost.

Automatic calibration already avoids this by deriving an output camera
matrix with :func:`cv2.getOptimalNewCameraMatrix`, which keeps the full
original image content. The live camera pipeline applies the same
correction, so the entire camera frame, including the bed edges, stays
visible.

Alignment points recorded by older versions refer to the previous
corrected frame. That frame and the content-preserving one differ only
by a scale and offset in normalized camera coordinates, so existing
points can be mapped into the new frame. Their normalized rays are
unchanged, which keeps an existing alignment valid without requiring
the lens to be calibrated again.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

Pos = tuple[float, float]


@dataclass(frozen=True)
class LensCorrection:
    """The lens correction applied to a frame, in OpenCV conventions."""

    camera_matrix: np.ndarray
    distortion: np.ndarray
    output_camera_matrix: np.ndarray


def content_preserving_camera_matrix(
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    size: tuple[int, int],
) -> np.ndarray:
    """
    The output camera matrix that keeps the full original frame.

    OpenCV's ``alpha`` of 1 retains every source pixel, including the
    corners that a wide-angle correction would otherwise push out of
    the frame.
    """
    if not np.any(distortion):
        return np.array(camera_matrix, dtype=np.float64)
    width, height = size
    output, _roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix,
        distortion,
        (width, height),
        1.0,
        (width, height),
    )
    return output


def frame_to_frame_matrix(
    source_matrix: np.ndarray, target_matrix: np.ndarray
) -> np.ndarray:
    """
    The pixel transform between two output camera matrices.

    Both matrices describe the same normalized, undistorted rays, so
    moving from one output frame to the other is a scale and offset.
    """
    scale_x = target_matrix[0, 0] / source_matrix[0, 0]
    scale_y = target_matrix[1, 1] / source_matrix[1, 1]
    offset_x = target_matrix[0, 2] - source_matrix[0, 2] * scale_x
    offset_y = target_matrix[1, 2] - source_matrix[1, 2] * scale_y
    return np.array(
        [
            [scale_x, 0, offset_x],
            [0, scale_y, offset_y],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )


def map_frame_points(
    points: Iterable[Pos],
    source_matrix: np.ndarray,
    target_matrix: np.ndarray,
) -> list[Pos]:
    """Map image points from one output camera matrix to another."""
    transform = frame_to_frame_matrix(source_matrix, target_matrix)
    mapped = []
    for x, y in points:
        mapped.append(
            (
                float(transform[0, 0] * x + transform[0, 2]),
                float(transform[1, 1] * y + transform[1, 2]),
            )
        )
    return mapped


__all__ = [
    "LensCorrection",
    "content_preserving_camera_matrix",
    "frame_to_frame_matrix",
    "map_frame_points",
]
