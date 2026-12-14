from datetime import UTC, datetime

import numpy as np
import pytest

from rayforge.camera.calibration.result import CalibrationResult
from rayforge.camera.models.camera import (
    ALIGNMENT_FRAME_VERSION,
    LEGACY_ALIGNMENT_FRAME_VERSION,
    Camera,
    CameraSourceType,
)


def test_camera_initialization():
    camera = Camera("Test Camera", "device123")
    assert camera.id
    assert camera.name == "Test Camera"
    assert camera.device_id == "device123"
    assert camera.source_type is CameraSourceType.LOCAL_DEVICE
    assert not camera.enabled
    assert camera.image_to_world is None
    assert camera.resolution is None
    assert camera.distortion_k1 == 0.0
    assert camera.distortion_k2 == 0.0
    assert camera.distortion_k3 == 0.0
    assert camera.distortion_p1 == 0.0
    assert camera.distortion_p2 == 0.0
    assert camera.camera_matrix_fx is None
    assert camera.camera_matrix_fy is None
    assert camera.camera_matrix_cx is None
    assert camera.camera_matrix_cy is None
    assert not camera.has_calibration


def test_camera_setters():
    camera = Camera("Initial Name", "initial_device")
    camera.name = "New Name"
    camera.device_id = "new_device"
    camera.enabled = True
    assert camera.name == "New Name"
    assert camera.device_id == "new_device"
    assert camera.enabled


def test_distortion_coefficients():
    camera = Camera("Test", "0")
    camera.distortion_k1 = -0.1
    camera.distortion_k2 = 0.05
    camera.distortion_k3 = 0.02
    camera.distortion_p1 = 0.001
    camera.distortion_p2 = -0.002

    assert camera.distortion_k1 == pytest.approx(-0.1)
    assert camera.distortion_k2 == pytest.approx(0.05)
    assert camera.distortion_k3 == pytest.approx(0.02)
    assert camera.distortion_p1 == pytest.approx(0.001)
    assert camera.distortion_p2 == pytest.approx(-0.002)


def test_distortion_setter_ignores_unchanged_value():
    camera = Camera("Test", "0")
    received = []

    def on_changed(sender):
        received.append(sender)

    camera.changed.connect(on_changed)

    camera.distortion_k1 = 0.5
    first_date = camera.calibration_date
    camera.distortion_k1 = 0.5

    assert len(received) == 1
    assert camera.calibration_date == first_date


def test_get_distortion_coeffs():
    camera = Camera("Test", "0")
    camera.distortion_k1 = -0.1
    camera.distortion_k2 = 0.05
    camera.distortion_p1 = 0.001
    camera.distortion_p2 = -0.002
    camera.distortion_k3 = 0.02

    coeffs = camera.get_distortion_coeffs()
    assert coeffs.shape == (5,)
    assert coeffs[0] == pytest.approx(-0.1)
    assert coeffs[1] == pytest.approx(0.05)
    assert coeffs[2] == pytest.approx(0.001)
    assert coeffs[3] == pytest.approx(-0.002)
    assert coeffs[4] == pytest.approx(0.02)


def test_camera_matrix_properties():
    camera = Camera("Test", "0")
    camera.camera_matrix_fx = 800.0
    camera.camera_matrix_fy = 810.0
    camera.camera_matrix_cx = 320.0
    camera.camera_matrix_cy = 240.0

    assert camera.camera_matrix_fx == 800.0
    assert camera.camera_matrix_fy == 810.0
    assert camera.camera_matrix_cx == 320.0
    assert camera.camera_matrix_cy == 240.0
    assert camera.has_calibration


def test_has_calibration():
    camera = Camera("Test", "0")
    assert not camera.has_calibration

    camera.camera_matrix_fx = 800.0
    assert not camera.has_calibration

    camera.camera_matrix_fy = 810.0
    assert not camera.has_calibration

    camera.camera_matrix_cx = 320.0
    assert not camera.has_calibration

    camera.camera_matrix_cy = 240.0
    assert camera.has_calibration


def test_get_camera_matrix():
    camera = Camera("Test", "0")
    assert camera.get_camera_matrix() is None

    camera.camera_matrix_fx = 800.0
    camera.camera_matrix_fy = 810.0
    camera.camera_matrix_cx = 320.0
    camera.camera_matrix_cy = 240.0

    matrix = camera.get_camera_matrix()
    assert matrix is not None
    assert matrix.shape == (3, 3)
    assert matrix[0, 0] == pytest.approx(800.0)
    assert matrix[1, 1] == pytest.approx(810.0)
    assert matrix[0, 2] == pytest.approx(320.0)
    assert matrix[1, 2] == pytest.approx(240.0)
    assert matrix[2, 2] == pytest.approx(1.0)


def test_set_calibration_result():
    camera = Camera("Test", "0")
    assert not camera.has_calibration

    camera_matrix = np.array(
        [[800.0, 0.0, 320.0], [0.0, 810.0, 240.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    distortion_coeffs = np.array([-0.1, 0.05, 0.001, -0.002, 0.02])
    calibration_date = datetime(2024, 1, 15, 10, 30, 0, tzinfo=UTC)

    result = CalibrationResult(
        camera_matrix=camera_matrix,
        distortion_coeffs=distortion_coeffs,
        rms_error=0.35,
        image_size=(640, 480),
        num_frames_used=15,
        reprojection_errors=[0.1, 0.2, 0.3],
        calibration_date=calibration_date,
    )

    camera.set_calibration_result(result)

    assert camera.has_calibration
    assert camera.camera_matrix_fx == pytest.approx(800.0)
    assert camera.camera_matrix_fy == pytest.approx(810.0)
    assert camera.camera_matrix_cx == pytest.approx(320.0)
    assert camera.camera_matrix_cy == pytest.approx(240.0)

    assert camera.distortion_k1 == pytest.approx(-0.1)
    assert camera.distortion_k2 == pytest.approx(0.05)
    assert camera.distortion_p1 == pytest.approx(0.001)
    assert camera.distortion_p2 == pytest.approx(-0.002)
    assert camera.distortion_k3 == pytest.approx(0.02)

    assert camera.calibration_rms == pytest.approx(0.35)
    assert camera.calibration_date == calibration_date
    assert camera.calibration_image_size == (640, 480)
    assert camera.calibration_frames_used == 15


def test_set_calibration_result_type_error():
    camera = Camera("Test", "0")
    with pytest.raises(TypeError):
        camera.set_calibration_result("not a result")


def test_to_from_json():
    camera = Camera("JSON Camera", "json_device")
    camera.enabled = True
    serialized = camera.to_dict()
    assert serialized["device_id"] == "json_device"
    assert serialized["source_config"]["device_id"] == "json_device"
    json_str = camera.to_json()
    reconstructed_camera = Camera.from_json(json_str)

    assert reconstructed_camera.id == camera.id
    assert reconstructed_camera.name == camera.name
    assert reconstructed_camera.device_id == camera.device_id
    assert reconstructed_camera.enabled == camera.enabled

    image_points = [
        (1.234, 2.345),
        (3.234, 4.345),
        (5.678, 7.890),
        (9.012, 1.234),
    ]
    world_points = [(0.0, 0.0), (3.0, 4.0), (5.0, 6.0), (7.0, 8.0)]
    camera.image_to_world = (image_points, world_points)
    json_str_with_points = camera.to_json()
    reconstructed_camera_with_points = Camera.from_json(json_str_with_points)

    assert reconstructed_camera_with_points.image_to_world is not None
    assert reconstructed_camera_with_points.image_to_world is not None
    reconstructed_image_points, reconstructed_world_points = (
        reconstructed_camera_with_points.image_to_world
    )

    for i in range(len(image_points)):
        assert reconstructed_image_points[i][0] == pytest.approx(
            image_points[i][0]
        )
        assert reconstructed_image_points[i][1] == pytest.approx(
            image_points[i][1]
        )
        assert reconstructed_world_points[i][0] == pytest.approx(
            world_points[i][0]
        )
        assert reconstructed_world_points[i][1] == pytest.approx(
            world_points[i][1]
        )

    camera.image_to_world = None
    json_str_no_points = camera.to_json()
    reconstructed_camera_no_points = Camera.from_json(json_str_no_points)
    assert reconstructed_camera_no_points.image_to_world is None


def test_to_from_json_with_calibration():
    camera = Camera("Calibrated Camera", "cal_device")

    camera_matrix = np.array(
        [[800.0, 0.0, 320.0], [0.0, 810.0, 240.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    distortion_coeffs = np.array([-0.1, 0.05, 0.001, -0.002, 0.02])
    calibration_date = datetime(2024, 1, 15, 10, 30, 0, tzinfo=UTC)

    result = CalibrationResult(
        camera_matrix=camera_matrix,
        distortion_coeffs=distortion_coeffs,
        rms_error=0.35,
        image_size=(640, 480),
        num_frames_used=15,
        calibration_date=calibration_date,
    )

    camera.set_calibration_result(result)

    json_str = camera.to_json()
    reconstructed = Camera.from_json(json_str)

    assert reconstructed.has_calibration
    assert reconstructed.camera_matrix_fx == pytest.approx(800.0)
    assert reconstructed.camera_matrix_fy == pytest.approx(810.0)
    assert reconstructed.camera_matrix_cx == pytest.approx(320.0)
    assert reconstructed.camera_matrix_cy == pytest.approx(240.0)

    assert reconstructed.distortion_k1 == pytest.approx(-0.1)
    assert reconstructed.distortion_k2 == pytest.approx(0.05)
    assert reconstructed.distortion_p1 == pytest.approx(0.001)
    assert reconstructed.distortion_p2 == pytest.approx(-0.002)
    assert reconstructed.distortion_k3 == pytest.approx(0.02)

    assert reconstructed.calibration_rms == pytest.approx(0.35)
    assert reconstructed.calibration_image_size == (640, 480)
    assert reconstructed.calibration_frames_used == 15


def test_set_image_to_world():
    camera = Camera("Test Camera", "0")
    image_points = [(100, 100), (500, 100), (500, 400), (100, 400)]
    world_points = [(0, 100), (100, 100), (100, 0), (0, 0)]
    camera.image_to_world = (image_points, world_points)
    assert len(camera.image_to_world[0]) == 4
    assert camera.image_to_world[0][0] == (100, 100)
    assert camera.image_to_world[1][0] == (0, 100)

    with pytest.raises(ValueError):
        camera.image_to_world = ([(0, 0)], [(0, 0)])


def test_alignment_frame_version_round_trip():
    camera = Camera("Test Camera", "0")
    camera.image_to_world = (
        [(100, 100), (500, 100), (500, 400), (100, 400)],
        [(0, 100), (100, 100), (100, 0), (0, 0)],
    )
    camera.alignment_frame_version = ALIGNMENT_FRAME_VERSION

    restored = Camera.from_json(camera.to_json())

    assert restored.alignment_frame_version == ALIGNMENT_FRAME_VERSION


def test_legacy_alignment_data_loads_as_legacy_frame():
    camera = Camera.from_dict(
        {
            "name": "Legacy Camera",
            "device_id": "0",
            "image_to_world": [
                {"image": "100, 100", "world": "0, 100"},
                {"image": "500, 100", "world": "100, 100"},
                {"image": "500, 400", "world": "100, 0"},
                {"image": "100, 400", "world": "0, 0"},
            ],
        }
    )

    assert camera.alignment_frame_version == LEGACY_ALIGNMENT_FRAME_VERSION


def test_alignment_frame_version_is_not_saved_without_alignment():
    camera = Camera("Test Camera", "0")

    assert "alignment_frame_version" not in camera.to_dict()


def test_settings_changed_signal():
    camera = Camera("Test", "0")
    signal_received = []

    def on_settings_changed(sender):
        signal_received.append(sender)

    camera.settings_changed.connect(on_settings_changed)

    camera.distortion_k1 = 0.1
    assert len(signal_received) == 1

    camera.camera_matrix_fx = 800.0
    assert len(signal_received) == 2

    camera.distortion_k1 = 0.2
    assert len(signal_received) == 3


def test_resolution_property():
    camera = Camera("Test", "0")
    assert camera.resolution is None

    camera.resolution = (1920, 1080)
    assert camera.resolution == (1920, 1080)

    camera.resolution = None
    assert camera.resolution is None

    with pytest.raises(ValueError):
        camera.resolution = (0, 1080)

    with pytest.raises(ValueError):
        camera.resolution = "invalid"  # type: ignore[assignment]


def test_resolution_serialization():
    camera = Camera("Test", "0")
    camera.resolution = (1920, 1080)
    data = camera.to_dict()
    assert data["resolution"] == [1920, 1080]

    restored = Camera.from_dict(data)
    assert restored.resolution == (1920, 1080)

    camera.resolution = None
    data = camera.to_dict()
    assert data["resolution"] is None
    restored = Camera.from_dict(data)
    assert restored.resolution is None


def test_resolution_settings_changed_signal():
    camera = Camera("Test", "0")
    signal_received = []

    def on_settings_changed(sender):
        signal_received.append(sender)

    camera.settings_changed.connect(on_settings_changed)

    camera.resolution = (1280, 720)
    assert len(signal_received) == 1

    camera.resolution = (1280, 720)
    assert len(signal_received) == 1

    camera.resolution = None
    assert len(signal_received) == 2


def test_source_uri_and_type_roundtrip():
    camera = Camera(
        "Network Camera",
        source_type=CameraSourceType.HTTP_STREAM,
        source_config={"uri": "https://camera.local/mjpeg"},
    )
    data = camera.to_dict()
    assert data["source_type"] == CameraSourceType.HTTP_STREAM.value
    assert data["source_config"] == {"uri": "https://camera.local/mjpeg"}

    restored = Camera.from_dict(data)
    assert restored.source_type is CameraSourceType.HTTP_STREAM
    assert restored.source_uri == "https://camera.local/mjpeg"


def test_source_config_preserves_unknown_attributes():
    camera = Camera(
        "Network Camera",
        source_type=CameraSourceType.HTTP_SNAPSHOT,
        source_config={
            "uri": "https://camera.local/image.jpg",
            "timeout_seconds": 7,
            "future_option": {"enabled": True},
        },
    )

    restored = Camera.from_dict(camera.to_dict())

    assert restored.source_config == camera.source_config


def test_network_camera_does_not_write_legacy_device_id():
    camera = Camera(
        "Network Camera",
        source_type=CameraSourceType.HTTP_SNAPSHOT,
        source_config={"uri": "https://camera.local/image.jpg"},
    )

    assert "device_id" not in camera.to_dict()


def test_legacy_device_id_migrates_to_source_config():
    camera = Camera.from_dict({"name": "Legacy Cam", "device_id": "0"})
    assert camera.source_type is CameraSourceType.LOCAL_DEVICE
    assert camera.device_id == "0"
    assert camera.source_config["device_id"] == "0"


def _camera_with_alignment(
    calibration: datetime | None, alignment: datetime | None
) -> Camera:
    camera = Camera("Test", "0")
    camera._calibration_date = calibration
    camera._alignment_date = alignment
    camera._image_to_world = (
        ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)),
        ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)),
    )
    return camera


def test_alignment_valid_naive_calibration_interpreted_as_utc():
    """A naive stored calibration date must compare against the aware
    UTC alignment timestamp without raising."""
    camera = _camera_with_alignment(
        calibration=datetime.fromisoformat("2024-01-15T10:30:00"),
        alignment=datetime(2026, 1, 15, 10, 30, 0, tzinfo=UTC),
    )
    assert camera.alignment_valid is True


def test_alignment_valid_naive_alignment_interpreted_as_utc():
    camera = _camera_with_alignment(
        calibration=datetime(2026, 1, 15, 10, 30, 0, tzinfo=UTC),
        alignment=datetime.fromisoformat("2024-01-15T10:30:00"),
    )
    assert camera.alignment_valid is False


def test_alignment_valid_missing_calibration_is_valid():
    camera = _camera_with_alignment(calibration=None, alignment=None)
    assert camera.alignment_valid is True


def test_calibration_result_default_date_is_aware():
    result = CalibrationResult(
        camera_matrix=np.eye(3),
        distortion_coeffs=np.zeros(5),
        rms_error=0.5,
        image_size=(640, 480),
        num_frames_used=10,
    )
    assert result.calibration_date.tzinfo is not None


def test_calibration_result_round_trip_naive_date():
    data = {
        "camera_matrix": np.eye(3).tolist(),
        "distortion_coeffs": np.zeros(5).tolist(),
        "rms_error": 0.5,
        "image_size": [640, 480],
        "num_frames_used": 10,
        "reprojection_errors": [],
        "calibration_date": "2024-01-15T10:30:00",
    }
    result = CalibrationResult.from_dict(data)
    assert result.calibration_date.tzinfo is not None


def test_from_dict_naive_dates_become_aware():
    data = {
        "name": "Test",
        "device_id": "0",
        "enabled": True,
        "image_to_world": [
            {"image": "0.0, 0.0", "world": "0.0, 0.0"},
            {"image": "1.0, 1.0", "world": "1.0, 1.0"},
            {"image": "2.0, 2.0", "world": "2.0, 2.0"},
            {"image": "3.0, 3.0", "world": "3.0, 3.0"},
        ],
        "calibration_date": "2024-01-15T10:30:00",
        "alignment_date": "2024-01-15T10:30:00",
    }
    camera = Camera.from_dict(data)
    assert camera._calibration_date is not None
    assert camera._calibration_date.tzinfo is not None
    assert camera._alignment_date is not None
    assert camera._alignment_date.tzinfo is not None
    assert camera.alignment_valid is True


def test_outside_view_defaults():
    camera = Camera("Test Camera", "0")
    assert camera.outside_view_enabled is False
    assert camera.outside_view_margin_mm == 30.0
    assert camera.outside_view_transparency == 0.65


def test_outside_view_old_config_loads_with_defaults():
    camera = Camera.from_dict({"name": "Old Camera", "device_id": "0"})
    assert camera.outside_view_enabled is False
    assert camera.outside_view_margin_mm == 30.0
    assert camera.outside_view_transparency == 0.65
    assert "outside_view_enabled" not in camera.extra


def test_outside_view_round_trip():
    camera = Camera("Test Camera", "0")
    camera.outside_view_enabled = True
    camera.outside_view_margin_mm = 42.5
    camera.outside_view_transparency = 0.3

    restored = Camera.from_json(camera.to_json())

    assert restored.outside_view_enabled is True
    assert restored.outside_view_margin_mm == 42.5
    assert restored.outside_view_transparency == 0.3
    assert not any(k.startswith("outside_view") for k in restored.extra)


def test_outside_view_values_are_clamped():
    camera = Camera("Test Camera", "0")
    camera.outside_view_margin_mm = 150
    assert camera.outside_view_margin_mm == 100.0
    camera.outside_view_margin_mm = -5
    assert camera.outside_view_margin_mm == 0.0
    camera.outside_view_transparency = 1.5
    assert camera.outside_view_transparency == 1.0
    camera.outside_view_transparency = -0.5
    assert camera.outside_view_transparency == 0.0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_outside_view_rejects_nonfinite(value):
    camera = Camera("Test Camera", "0")
    with pytest.raises(ValueError):
        camera.outside_view_margin_mm = value
    with pytest.raises(ValueError):
        camera.outside_view_transparency = value
    assert camera.outside_view_margin_mm == 30.0
    assert camera.outside_view_transparency == 0.65


def test_outside_view_rejects_wrong_types():
    camera = Camera("Test Camera", "0")
    with pytest.raises(TypeError):
        camera.outside_view_enabled = 1  # type: ignore[assignment]
    with pytest.raises(TypeError):
        camera.outside_view_margin_mm = "10"  # type: ignore[assignment]
    with pytest.raises(TypeError):
        camera.outside_view_transparency = None  # type: ignore[assignment]


def test_outside_view_setters_emit_signals():
    camera = Camera("Test Camera", "0")
    changed = []
    settings_changed = []
    camera.changed.connect(changed.append, weak=False)
    camera.settings_changed.connect(settings_changed.append, weak=False)

    camera.outside_view_enabled = True
    camera.outside_view_margin_mm = 10
    camera.outside_view_transparency = 0.5
    assert len(changed) == 3
    # The outside view is display-only; it must not invalidate capture
    # or processing settings.
    assert len(settings_changed) == 0

    camera.outside_view_enabled = True
    camera.outside_view_margin_mm = 10.0
    camera.outside_view_transparency = 0.5
    assert len(changed) == 3
    assert len(settings_changed) == 0
