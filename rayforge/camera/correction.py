"""Content-preserving lens correction.

Correcting a wide-angle frame with the calibrated camera matrix as the
output matrix magnifies the image: the corrected frame keeps its size,
so content near the frame border is pushed out of it and lost.

The content-preserving output matrix fits the undistorted frame border
into the frame. It only uses the radius where the distortion model is
still one-to-one, so border pixels beyond the fold of the polynomial do
not shrink or mirror the result. The live camera pipeline applies the
same correction, so the entire camera frame, including the bed edges,
stays visible.

Alignment points recorded by older versions refer to the previous
corrected frame. That frame and the content-preserving one differ only
by a scale and offset in normalized camera coordinates, so existing
points can be mapped into the new frame. Their normalized rays are
unchanged, which keeps an existing alignment valid without requiring
the lens to be calibrated again.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from .outside_view import radial_limit

Pos = tuple[float, float]

# Number of samples along each frame edge used to fit the output matrix.
_BORDER_SAMPLES = 256


@dataclass(frozen=True)
class LensCorrection:
    """The lens correction applied to a frame, in OpenCV conventions."""

    camera_matrix: np.ndarray
    distortion: np.ndarray
    output_camera_matrix: np.ndarray
    maps: tuple[np.ndarray, np.ndarray] | None = None


def _radial_scale(distortion: np.ndarray, r2: np.ndarray) -> np.ndarray:
    k1, k2, _p1, _p2, k3 = (list(np.ravel(distortion)) + [0.0] * 5)[:5]
    return 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2


def _frame_border_rays(
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    size: tuple[int, int],
    limit: float,
) -> np.ndarray:
    """
    Normalized undistorted rays of the frame border, clamped to the
    radius where the distortion model is still one-to-one.

    Border pixels whose distorted radius lies beyond the largest radius
    the model can produce have no undistorted ray at all; iterative
    undistortion returns garbage for them. They are clamped to the
    limit in their direction instead.
    """
    width, height = size
    n = _BORDER_SAMPLES
    xs = np.linspace(0, width - 1, n)
    ys = np.linspace(0, height - 1, n)
    border = np.concatenate(
        [
            np.stack([xs, np.zeros(n)], axis=1),
            np.stack([xs, np.full(n, height - 1.0)], axis=1),
            np.stack([np.zeros(n), ys], axis=1),
            np.stack([np.full(n, width - 1.0), ys], axis=1),
        ]
    )
    rays = cv2.undistortPoints(
        border.reshape(-1, 1, 2), camera_matrix, distortion
    ).reshape(-1, 2)
    if not math.isfinite(limit):
        return rays

    fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
    cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
    xd = (border[:, 0] - cx) / fx
    yd = (border[:, 1] - cy) / fy
    rd = np.hypot(xd, yd)
    rd_max = limit * float(_radial_scale(distortion, np.array(limit**2)))

    r = np.hypot(rays[:, 0], rays[:, 1])
    bad = (rd >= rd_max) | (r > limit) | ~np.isfinite(r)
    if np.any(bad):
        direction = np.stack([xd[bad], yd[bad]], axis=1)
        norm = np.maximum(np.hypot(direction[:, 0], direction[:, 1]), 1e-12)
        rays[bad] = direction / norm[:, None] * limit
    return rays


def content_preserving_camera_matrix(
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    size: tuple[int, int],
) -> np.ndarray:
    """
    The output camera matrix that keeps the full original frame.

    Fits the undistorted frame border into the frame with one scale for
    both axes, keeping the calibrated pixel aspect ratio. OpenCV's
    ``getOptimalNewCameraMatrix`` with ``alpha`` of 1 does the same for
    calibrations whose distortion model is one-to-one over the whole
    frame, but fails beyond the fold of the polynomial: it yields huge,
    anisotropic rays and a tiny, squashed output with mirrored content.
    """
    if not np.any(distortion):
        return np.array(camera_matrix, dtype=np.float64)
    camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
    distortion = np.asarray(distortion, dtype=np.float64)
    width, height = size
    limit = radial_limit(distortion)
    rays = _frame_border_rays(camera_matrix, distortion, size, limit)
    x_min, y_min = rays.min(axis=0)
    x_max, y_max = rays.max(axis=0)

    fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
    scale = min(
        (width - 1) / ((x_max - x_min) * fx),
        (height - 1) / ((y_max - y_min) * fy),
    )
    fx_out, fy_out = fx * scale, fy * scale
    cx_out = -x_min * fx_out + ((width - 1) - (x_max - x_min) * fx_out) / 2
    cy_out = -y_min * fy_out + ((height - 1) - (y_max - y_min) * fy_out) / 2
    return np.array(
        [[fx_out, 0, cx_out], [0, fy_out, cy_out], [0, 0, 1]],
        dtype=np.float64,
    )


def undistort_maps(
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    output_camera_matrix: np.ndarray,
    size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    ``cv2.remap`` maps for the correction, with pixels beyond the
    one-to-one radius of the model left empty instead of mirrored.
    """
    width, height = size
    map_x, map_y = cv2.initUndistortRectifyMap(
        camera_matrix,
        distortion,
        None,
        output_camera_matrix,
        (width, height),
        cv2.CV_32FC1,
    )
    limit = radial_limit(distortion)
    if math.isfinite(limit):
        cols, rows = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        x = (cols - output_camera_matrix[0, 2]) / output_camera_matrix[0, 0]
        y = (rows - output_camera_matrix[1, 2]) / output_camera_matrix[1, 1]
        outside = x * x + y * y >= limit * limit
        map_x[outside] = -1.0
        map_y[outside] = -1.0
    return cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)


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
    "undistort_maps",
]
