import cv2
import numpy as np
import pytest

from rayforge.camera.correction import (
    _frame_border_rays,
    content_preserving_camera_matrix,
    undistort_maps,
)
from rayforge.camera.outside_view import radial_limit

_SIZE = (640, 480)
_WIDE_ANGLE_DISTORTION = np.array([-0.5, 0.2, 0.0, 0.0, -0.05])


def _camera_matrix(focal: float = 400.0) -> np.ndarray:
    width, height = _SIZE
    return np.array(
        [
            [focal, 0.0, width / 2],
            [0.0, focal, height / 2],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def test_content_preserving_matrix_matches_opencv_without_folding():
    camera_matrix = _camera_matrix(focal=500.0)
    distortion = np.array([-0.35, 0.12, 0.0, 0.0, 0.0])
    expected, _roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix, distortion, _SIZE, 1.0, _SIZE
    )

    output = content_preserving_camera_matrix(camera_matrix, distortion, _SIZE)

    np.testing.assert_allclose(output, expected, rtol=1e-3, atol=0.1)


def test_content_preserving_matrix_keeps_aspect_ratio():
    camera_matrix = _camera_matrix()
    camera_matrix[1, 1] = 410.0

    output = content_preserving_camera_matrix(
        camera_matrix, _WIDE_ANGLE_DISTORTION, _SIZE
    )

    expected_ratio = camera_matrix[0, 0] / camera_matrix[1, 1]
    assert output[0, 0] / output[1, 1] == pytest.approx(expected_ratio)


def test_content_preserving_matrix_keeps_the_border_in_frame():
    camera_matrix = _camera_matrix()
    output = content_preserving_camera_matrix(
        camera_matrix, _WIDE_ANGLE_DISTORTION, _SIZE
    )
    limit = radial_limit(_WIDE_ANGLE_DISTORTION)
    width, height = _SIZE
    rays = _frame_border_rays(
        camera_matrix, _WIDE_ANGLE_DISTORTION, _SIZE, limit
    )

    px = output[0, 0] * rays[:, 0] + output[0, 2]
    py = output[1, 1] * rays[:, 1] + output[1, 2]

    assert px.min() >= -1e-6
    assert px.max() <= width - 1 + 1e-6
    assert py.min() >= -1e-6
    assert py.max() <= height - 1 + 1e-6


def test_undistort_maps_blank_pixels_beyond_the_fold():
    camera_matrix = _camera_matrix()
    output = content_preserving_camera_matrix(
        camera_matrix, _WIDE_ANGLE_DISTORTION, _SIZE
    )
    limit = radial_limit(_WIDE_ANGLE_DISTORTION)
    width, height = _SIZE

    maps = undistort_maps(camera_matrix, _WIDE_ANGLE_DISTORTION, output, _SIZE)
    map_x, map_y = cv2.convertMaps(maps[0], maps[1], cv2.CV_32FC1)

    cols, rows = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    x = (cols - output[0, 2]) / output[0, 0]
    y = (rows - output[1, 2]) / output[1, 1]
    beyond = x * x + y * y >= limit * limit

    blank = (map_x == -1.0) & (map_y == -1.0)
    assert blank.any()
    np.testing.assert_array_equal(blank, beyond)
