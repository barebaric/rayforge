import json
import logging
import math
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
from blinker import Signal

from ..source import source_config_to_dict
from .source_type import CameraSourceType

logger = logging.getLogger(__name__)
Pos = tuple[float, float]
PointList = Sequence[Pos]

OUTSIDE_VIEW_MAX_MARGIN_MM = 100.0

# Version of the processed-frame coordinate system that alignment
# points refer to. Version 1 is the frame produced by undistorting with
# the calibrated camera matrix. Version 2 is the content-preserving
# frame produced with an optimal output camera matrix. Points from
# older versions are mapped into the current frame when used, so an
# existing alignment remains valid after upgrading.
LEGACY_ALIGNMENT_FRAME_VERSION = 1
ALIGNMENT_FRAME_VERSION = 2


def _as_utc(dt: datetime | None) -> datetime | None:
    """Interpret a possibly naive datetime as UTC.

    Older stored calibration/alignment dates were written without a
    timezone offset. The model stores fresh timestamps as UTC-aware, so
    naive values are assumed to be UTC as well, making the two
    comparable.
    """
    if dt is None or dt.tzinfo is not None:
        return dt
    return dt.replace(tzinfo=UTC)


class Camera:
    """A pure data model representing the configuration of a camera."""

    def __init__(
        self,
        name: str,
        device_id: str | None = None,
        *,
        camera_id: str | None = None,
        source_type: CameraSourceType = CameraSourceType.LOCAL_DEVICE,
        source_config: dict[str, Any] | None = None,
    ):
        self._id: str = camera_id or str(uuid.uuid4())
        self._name: str = name
        self._enabled: bool = False
        self._source_type = CameraSourceType(source_type)
        self._source_config: dict[str, Any] = dict(source_config or {})
        if device_id is not None and "device_id" not in self._source_config:
            self._source_config["device_id"] = device_id
        # None indicates auto white balance, float for manual Kelvin
        self._white_balance: float | None = None
        self._contrast: float = 50.0
        self._brightness: float = 0.0  # Default brightness (0 = no change)
        self._transparency: float = 0.2

        # Noise Reduction (0.0 to 1.0)
        # 0.0 = No denoise, 1.0 = Max smoothing (high latency/ghosting)
        self._denoise: float = 0.0

        self._prefer_yuyv: bool = False

        # Optional camera view around the workspace, drawn on the work
        # surface only outside the workspace rectangle.
        self._outside_view_enabled: bool = False
        self._outside_view_margin_mm: float = 30.0
        self._outside_view_transparency: float = 0.65

        self._resolution: tuple[int, int] | None = None

        # Lens calibration parameters
        # Distortion coefficients: k1, k2, p1, p2, k3 (OpenCV order)
        self._distortion_k1: float = 0.0
        self._distortion_k2: float = 0.0
        self._distortion_p1: float = 0.0
        self._distortion_p2: float = 0.0
        self._distortion_k3: float = 0.0

        # Camera matrix parameters (needed for proper undistortion)
        self._camera_matrix_fx: float | None = None
        self._camera_matrix_fy: float | None = None
        self._camera_matrix_cx: float | None = None
        self._camera_matrix_cy: float | None = None

        # Calibration metadata
        self._calibration_rms: float | None = None
        self._calibration_date: datetime | None = None
        self._calibration_image_size: tuple[int, int] | None = None
        self._calibration_frames_used: int | None = None

        # Properties for camera alignment points
        self._image_to_world: tuple[PointList, PointList] | None = None
        self._alignment_date: datetime | None = None
        self._alignment_frame_version: int = LEGACY_ALIGNMENT_FRAME_VERSION

        # Signals
        self.changed = Signal()
        self.settings_changed = Signal()
        self.extra: dict[str, Any] = {}

    @property
    def id(self) -> str:
        return self._id

    @property
    def name(self) -> str:
        return self._name

    @name.setter
    def name(self, value: str):
        if self._name == value:
            return
        logger.debug(f"Camera name changed from '{self._name}' to '{value}'")
        self._name = value
        self.changed.send(self)

    @property
    def source_type(self) -> CameraSourceType:
        return self._source_type

    @source_type.setter
    def source_type(self, value: CameraSourceType | str):
        normalized = CameraSourceType(value)
        if self._source_type == normalized:
            return
        logger.debug(
            "Camera source_type changed from '%s' to '%s'",
            self._source_type,
            normalized,
        )
        self._source_type = normalized
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def source_config(self) -> dict[str, Any]:
        return dict(self._source_config)

    @source_config.setter
    def source_config(self, value: dict[str, Any]):
        if not isinstance(value, dict):
            raise TypeError("source_config must be a dict.")
        if self._source_config == value:
            return
        self._source_config = dict(value)
        self.changed.send(self)
        self.settings_changed.send(self)

    def update_source_config(self, **kwargs: Any) -> None:
        updated = dict(self._source_config)
        updated.update(kwargs)
        self.source_config = updated

    @property
    def device_id(self) -> str:
        return str(self._source_config.get("device_id", ""))

    @device_id.setter
    def device_id(self, value: str):
        if self.device_id == value:
            return
        logger.debug(
            "Camera device_id changed from '%s' to '%s'",
            self.device_id,
            value,
        )
        updated = dict(self._source_config)
        updated["device_id"] = value
        self._source_config = updated
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def source_uri(self) -> str:
        return str(self._source_config.get("uri", ""))

    @source_uri.setter
    def source_uri(self, value: str):
        if self.source_uri == value:
            return
        updated = dict(self._source_config)
        updated["uri"] = value
        self._source_config = updated
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool):
        if self._enabled == value:
            return
        logger.debug(f"Camera enabled changed from {self._enabled} to {value}")
        self._enabled = value
        self.changed.send(self)

    @property
    def white_balance(self) -> float | None:
        return self._white_balance

    @white_balance.setter
    def white_balance(self, value: float | None):
        if value is not None:
            if not isinstance(value, (int, float)):
                raise ValueError("White balance must be a number or None.")
            if not (2500 <= value <= 10000):
                logger.warning(
                    f"White balance value {value} is outside range "
                    "(2500-10000). Clamping to nearest bound."
                )
                value = max(2500, min(value, 10000))
        if self._white_balance == value:
            return
        logger.debug(
            f"Camera white_balance changed from {self._white_balance} to "
            f"{value}"
        )
        self._white_balance = value
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def contrast(self) -> float:
        return self._contrast

    @contrast.setter
    def contrast(self, value: float):
        if not isinstance(value, (int, float)):
            raise TypeError("Contrast must be a number.")
        if not (0.0 <= value <= 100.0):
            logger.warning(
                f"Contrast value {value} is outside range (0.0-100.0). "
                "Clamping to nearest bound."
            )
            value = max(0.0, min(value, 100.0))
        if self._contrast == value:
            return
        logger.debug(
            f"Camera contrast changed from {self._contrast} to {value}"
        )
        self._contrast = value
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def brightness(self) -> float:
        return self._brightness

    @brightness.setter
    def brightness(self, value: float):
        if not isinstance(value, (int, float)):
            raise TypeError("Brightness must be a number.")
        if not (-100.0 <= value <= 100.0):
            logger.warning(
                f"Brightness value {value} is outside range (-100.0-100.0). "
                "Clamping to nearest bound."
            )
            value = max(-100.0, min(value, 100.0))
        if self._brightness == value:
            return
        logger.debug(
            f"Camera brightness changed from {self._brightness} to {value}"
        )
        self._brightness = value
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def transparency(self) -> float:
        return self._transparency

    @transparency.setter
    def transparency(self, value: float):
        if not isinstance(value, (int, float)):
            raise TypeError("Transparency must be a number.")
        if not (0.0 <= value <= 1.0):
            logger.warning(
                f"Transparency value {value} is outside range (0.0-1.0). "
                "Clamping to nearest bound."
            )
            value = max(0.0, min(value, 1.0))
        if self._transparency == value:
            return
        logger.debug(
            f"Camera transparency changed from {self._transparency} to {value}"
        )
        self._transparency = value
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def denoise(self) -> float:
        """Temporal noise reduction factor (0.0 - 1.0)."""
        return self._denoise

    @denoise.setter
    def denoise(self, value: float):
        if not isinstance(value, (int, float)):
            raise TypeError("Denoise must be a number.")
        # Clamp between 0.0 (off) and 0.95 (extreme smoothing)
        value = max(0.0, min(value, 0.95))
        if self._denoise == value:
            return
        logger.debug(f"Camera denoise changed from {self._denoise} to {value}")
        self._denoise = value
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def prefer_yuyv(self) -> bool:
        """Whether to prefer YUYV format over MJPEG (fixes green artifacts)."""
        return self._prefer_yuyv

    @prefer_yuyv.setter
    def prefer_yuyv(self, value: bool):
        if not isinstance(value, bool):
            raise TypeError("prefer_yuyv must be a boolean.")
        if self._prefer_yuyv == value:
            return
        logger.debug(
            f"Camera prefer_yuyv changed from {self._prefer_yuyv} to {value}"
        )
        self._prefer_yuyv = value
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def outside_view_enabled(self) -> bool:
        """Whether to show the camera image around the workspace."""
        return self._outside_view_enabled

    @outside_view_enabled.setter
    def outside_view_enabled(self, value: bool):
        if not isinstance(value, bool):
            raise TypeError("outside_view_enabled must be a boolean.")
        if self._outside_view_enabled == value:
            return
        logger.debug(
            f"Camera outside_view_enabled changed from "
            f"{self._outside_view_enabled} to {value}"
        )
        self._outside_view_enabled = value
        self.changed.send(self)

    @property
    def outside_view_margin_mm(self) -> float:
        """Margin shown on each side of the workspace, in mm."""
        return self._outside_view_margin_mm

    @outside_view_margin_mm.setter
    def outside_view_margin_mm(self, value: float):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError("Outside view margin must be a number.")
        if not math.isfinite(value):
            raise ValueError("Outside view margin must be finite.")
        if not (0.0 <= value <= OUTSIDE_VIEW_MAX_MARGIN_MM):
            logger.warning(
                f"Outside view margin {value} is outside range "
                f"(0.0-{OUTSIDE_VIEW_MAX_MARGIN_MM}). "
                "Clamping to nearest bound."
            )
            value = max(0.0, min(value, OUTSIDE_VIEW_MAX_MARGIN_MM))
        value = float(value)
        if self._outside_view_margin_mm == value:
            return
        logger.debug(
            f"Camera outside_view_margin_mm changed from "
            f"{self._outside_view_margin_mm} to {value}"
        )
        self._outside_view_margin_mm = value
        self.changed.send(self)

    @property
    def outside_view_transparency(self) -> float:
        """Visibility of the outside view; higher is more visible."""
        return self._outside_view_transparency

    @outside_view_transparency.setter
    def outside_view_transparency(self, value: float):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError("Outside view transparency must be a number.")
        if not math.isfinite(value):
            raise ValueError("Outside view transparency must be finite.")
        if not (0.0 <= value <= 1.0):
            logger.warning(
                f"Outside view transparency {value} is outside range "
                "(0.0-1.0). Clamping to nearest bound."
            )
            value = max(0.0, min(value, 1.0))
        value = float(value)
        if self._outside_view_transparency == value:
            return
        logger.debug(
            f"Camera outside_view_transparency changed from "
            f"{self._outside_view_transparency} to {value}"
        )
        self._outside_view_transparency = value
        self.changed.send(self)

    @property
    def resolution(self) -> tuple[int, int] | None:
        return self._resolution

    @resolution.setter
    def resolution(self, value: tuple[int, int] | None):
        if value is not None:
            if not (
                isinstance(value, tuple)
                and len(value) == 2
                and isinstance(value[0], int)
                and isinstance(value[1], int)
            ):
                raise ValueError(
                    "Resolution must be a tuple of two ints (w, h) or None."
                )
            if value[0] <= 0 or value[1] <= 0:
                raise ValueError("Resolution values must be positive.")
        if self._resolution == value:
            return
        logger.debug(
            f"Camera resolution changed from {self._resolution} to {value}"
        )
        self._resolution = value
        self.changed.send(self)
        self.settings_changed.send(self)

    # --- Fisheye/Distortion Properties ---

    @property
    def distortion_k1(self) -> float:
        return self._distortion_k1

    @distortion_k1.setter
    def distortion_k1(self, value: float):
        value = float(value)
        if self._distortion_k1 == value:
            return
        self._distortion_k1 = value
        self._calibration_date = datetime.now(tz=UTC)
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def distortion_k2(self) -> float:
        return self._distortion_k2

    @distortion_k2.setter
    def distortion_k2(self, value: float):
        value = float(value)
        if self._distortion_k2 == value:
            return
        self._distortion_k2 = value
        self._calibration_date = datetime.now(tz=UTC)
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def distortion_p1(self) -> float:
        return self._distortion_p1

    @distortion_p1.setter
    def distortion_p1(self, value: float):
        value = float(value)
        if self._distortion_p1 == value:
            return
        self._distortion_p1 = value
        self._calibration_date = datetime.now(tz=UTC)
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def distortion_p2(self) -> float:
        return self._distortion_p2

    @distortion_p2.setter
    def distortion_p2(self, value: float):
        value = float(value)
        if self._distortion_p2 == value:
            return
        self._distortion_p2 = value
        self._calibration_date = datetime.now(tz=UTC)
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def distortion_k3(self) -> float:
        return self._distortion_k3

    @distortion_k3.setter
    def distortion_k3(self, value: float):
        value = float(value)
        if self._distortion_k3 == value:
            return
        self._distortion_k3 = value
        self._calibration_date = datetime.now(tz=UTC)
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def camera_matrix_fx(self) -> float | None:
        return self._camera_matrix_fx

    @camera_matrix_fx.setter
    def camera_matrix_fx(self, value: float | None):
        self._camera_matrix_fx = value
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def camera_matrix_fy(self) -> float | None:
        return self._camera_matrix_fy

    @camera_matrix_fy.setter
    def camera_matrix_fy(self, value: float | None):
        self._camera_matrix_fy = value
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def camera_matrix_cx(self) -> float | None:
        return self._camera_matrix_cx

    @camera_matrix_cx.setter
    def camera_matrix_cx(self, value: float | None):
        self._camera_matrix_cx = value
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def camera_matrix_cy(self) -> float | None:
        return self._camera_matrix_cy

    @camera_matrix_cy.setter
    def camera_matrix_cy(self, value: float | None):
        self._camera_matrix_cy = value
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def has_calibration(self) -> bool:
        return all(
            v is not None
            for v in [
                self._camera_matrix_fx,
                self._camera_matrix_fy,
                self._camera_matrix_cx,
                self._camera_matrix_cy,
            ]
        )

    def get_camera_matrix(self) -> np.ndarray | None:
        if not self.has_calibration:
            return None
        return np.array(
            [
                [self._camera_matrix_fx, 0, self._camera_matrix_cx],
                [0, self._camera_matrix_fy, self._camera_matrix_cy],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )

    def get_distortion_coeffs(self) -> np.ndarray:
        return np.array(
            [
                self._distortion_k1,
                self._distortion_k2,
                self._distortion_p1,
                self._distortion_p2,
                self._distortion_k3,
            ],
            dtype=np.float64,
        )

    # ---------------------------------------------

    @property
    def image_to_world(self) -> tuple[PointList, PointList] | None:
        return self._image_to_world

    @image_to_world.setter
    def image_to_world(self, value: tuple[PointList, PointList] | None):
        if value is not None:
            if not (isinstance(value, tuple) and len(value) == 2):
                raise ValueError(
                    "Corresponding points must be a tuple of two point lists."
                )
            image_points, world_points = value
            if not (
                isinstance(image_points, Sequence)
                and isinstance(world_points, Sequence)
            ):
                raise ValueError(
                    "Both elements of corresponding points must be sequences."
                )
            if len(image_points) < 4 or len(world_points) < 4:
                raise ValueError(
                    "At least 4 corresponding points are required."
                )
            if len(image_points) != len(world_points):
                raise ValueError(
                    "Image points and world points must have the same number "
                    "of entries."
                )
            for points in [image_points, world_points]:
                for p in points:
                    if not (
                        isinstance(p, tuple)
                        and len(p) == 2
                        and isinstance(p[0], (int, float))
                        and isinstance(p[1], (int, float))
                    ):
                        raise ValueError(
                            "Each point must be a tuple of two floats "
                            "(e.g., (x, y))."
                        )
        if self._image_to_world == value:
            return
        logger.debug(
            f"Camera image_to_world changed from "
            f"{self._image_to_world} to {value}"
        )
        self._image_to_world = value
        if value is not None:
            self._alignment_date = datetime.now(tz=UTC)
        else:
            self._alignment_date = None
        self.changed.send(self)
        self.settings_changed.send(self)

    def set_calibration_result(self, result):
        """
        Set camera calibration from a CalibrationResult object.

        Populates both the camera matrix parameters and distortion
        coefficients into the unified storage.

        Args:
            result: CalibrationResult from the calibrator
        """
        from ..calibration.result import CalibrationResult

        if not isinstance(result, CalibrationResult):
            raise TypeError("Expected CalibrationResult object")

        self._camera_matrix_fx = float(result.camera_matrix[0, 0])
        self._camera_matrix_fy = float(result.camera_matrix[1, 1])
        self._camera_matrix_cx = float(result.camera_matrix[0, 2])
        self._camera_matrix_cy = float(result.camera_matrix[1, 2])

        dist = result.distortion_coeffs.flatten()
        self._distortion_k1 = float(dist[0]) if len(dist) > 0 else 0.0
        self._distortion_k2 = float(dist[1]) if len(dist) > 1 else 0.0
        self._distortion_p1 = float(dist[2]) if len(dist) > 2 else 0.0
        self._distortion_p2 = float(dist[3]) if len(dist) > 3 else 0.0
        self._distortion_k3 = float(dist[4]) if len(dist) > 4 else 0.0

        self._calibration_rms = result.rms_error
        self._calibration_date = _as_utc(result.calibration_date)
        self._calibration_image_size = result.image_size
        self._calibration_frames_used = result.num_frames_used

        logger.debug(
            f"Camera calibration set from result: RMS={result.rms_error:.4f}"
        )
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def calibration_rms(self) -> float | None:
        return self._calibration_rms

    @property
    def calibration_date(self) -> datetime | None:
        return self._calibration_date

    @property
    def calibration_image_size(self) -> tuple[int, int] | None:
        return self._calibration_image_size

    @property
    def calibration_frames_used(self) -> int | None:
        return self._calibration_frames_used

    @property
    def alignment_date(self) -> datetime | None:
        return self._alignment_date

    @alignment_date.setter
    def alignment_date(self, value: datetime | None):
        if self._alignment_date == value:
            return
        self._alignment_date = value
        self.changed.send(self)
        self.settings_changed.send(self)

    @property
    def alignment_frame_version(self) -> int:
        """The frame version the stored alignment points refer to.

        New alignments record the version of the processed frame they
        were measured in, so points from an older correction can be
        mapped into the current one without asking the user to align
        again.
        """
        return self._alignment_frame_version

    @alignment_frame_version.setter
    def alignment_frame_version(self, value: int):
        self._alignment_frame_version = int(value)

    @property
    def has_alignment(self) -> bool:
        return self._image_to_world is not None

    @property
    def alignment_valid(self) -> bool:
        if not self.has_alignment:
            return False
        calibration = _as_utc(self._calibration_date)
        alignment = _as_utc(self._alignment_date)
        if calibration is None:
            return True
        if alignment is None:
            return False
        return alignment >= calibration

    @property
    def supports_hardware_controls(self) -> bool:
        return self.source_type is CameraSourceType.LOCAL_DEVICE

    def source_display_value(self) -> str:
        if self.source_type is CameraSourceType.LOCAL_DEVICE:
            return self.device_id
        return self.source_uri

    def to_dict(self) -> dict[str, Any]:
        data = {
            "id": self.id,
            "name": self.name,
            "enabled": self.enabled,
            "source_type": self.source_type.value,
            "source_config": source_config_to_dict(
                self.source_type, self.source_config
            ),
            "white_balance": self.white_balance,
            "contrast": self.contrast,
            "brightness": self.brightness,
            "transparency": self.transparency,
            "denoise": self.denoise,
            "prefer_yuyv": self.prefer_yuyv,
            "outside_view_enabled": self.outside_view_enabled,
            "outside_view_margin_mm": self.outside_view_margin_mm,
            "outside_view_transparency": self.outside_view_transparency,
            "distortion_k1": self.distortion_k1,
            "distortion_k2": self.distortion_k2,
            "distortion_p1": self.distortion_p1,
            "distortion_p2": self.distortion_p2,
            "distortion_k3": self.distortion_k3,
            "resolution": (
                list(self.resolution) if self.resolution is not None else None
            ),
        }
        if self.source_type is CameraSourceType.LOCAL_DEVICE:
            # Keep the legacy field for a temporary compatibility window so
            # users can return to an older Rayforge version after trying this
            # schema. Remove it after the migration has been established for
            # a few months.
            data["device_id"] = self.device_id
        if self.image_to_world is not None:
            data["alignment_frame_version"] = self._alignment_frame_version
            image_points, world_points = self.image_to_world
            data["image_to_world"] = [
                {
                    "image": f"{img[0]}, {img[1]}",
                    "world": f"{wld[0]}, {wld[1]}",
                }
                for img, wld in zip(image_points, world_points)
            ]
        else:
            data["image_to_world"] = None

        if self._alignment_date is not None:
            data["alignment_date"] = self._alignment_date.isoformat()

        if self._calibration_date is not None:
            data["calibration_date"] = self._calibration_date.isoformat()

        if self.has_calibration:
            data["camera_matrix_fx"] = self._camera_matrix_fx
            data["camera_matrix_fy"] = self._camera_matrix_fy
            data["camera_matrix_cx"] = self._camera_matrix_cx
            data["camera_matrix_cy"] = self._camera_matrix_cy
            data["calibration_rms"] = self._calibration_rms
            data["calibration_date"] = (
                self._calibration_date.isoformat()
                if self._calibration_date
                else None
            )
            data["calibration_image_size"] = (
                list(self._calibration_image_size)
                if self._calibration_image_size
                else None
            )
            data["calibration_frames_used"] = self._calibration_frames_used

        data.update(self.extra)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Camera":
        known_keys = {
            "id",
            "name",
            "device_id",
            "enabled",
            "source_type",
            "source_config",
            "white_balance",
            "contrast",
            "brightness",
            "transparency",
            "denoise",
            "prefer_yuyv",
            "outside_view_enabled",
            "outside_view_margin_mm",
            "outside_view_transparency",
            "image_to_world",
            "distortion_k1",
            "distortion_k2",
            "distortion_p1",
            "distortion_p2",
            "distortion_k3",
            "resolution",
            "camera_matrix_fx",
            "camera_matrix_fy",
            "camera_matrix_cx",
            "camera_matrix_cy",
            "calibration_rms",
            "calibration_date",
            "calibration_image_size",
            "calibration_frames_used",
            "alignment_date",
            "alignment_frame_version",
        }
        extra = {k: v for k, v in data.items() if k not in known_keys}
        source_config = dict(data.get("source_config") or {})
        legacy_device_id = data.get("device_id")
        if legacy_device_id and "device_id" not in source_config:
            source_config["device_id"] = legacy_device_id
        source_config = source_config_to_dict(
            CameraSourceType(
                data.get("source_type", CameraSourceType.LOCAL_DEVICE)
            ),
            source_config,
        )
        source_type = data.get("source_type", CameraSourceType.LOCAL_DEVICE)
        camera = cls(
            data["name"],
            legacy_device_id,
            camera_id=data.get("id"),
            source_type=source_type,
            source_config=source_config,
        )
        camera.enabled = data.get("enabled", camera.enabled)
        camera.white_balance = data.get("white_balance", None)
        camera.contrast = data.get("contrast", camera.contrast)
        camera.brightness = data.get("brightness", camera.brightness)
        camera.transparency = data.get("transparency", camera.transparency)
        camera.denoise = data.get("denoise", 0.0)
        camera.prefer_yuyv = data.get("prefer_yuyv", False)
        camera.outside_view_enabled = data.get(
            "outside_view_enabled", camera.outside_view_enabled
        )
        camera.outside_view_margin_mm = data.get(
            "outside_view_margin_mm", camera.outside_view_margin_mm
        )
        camera.outside_view_transparency = data.get(
            "outside_view_transparency", camera.outside_view_transparency
        )

        camera.distortion_k1 = data.get("distortion_k1", 0.0)
        camera.distortion_k2 = data.get("distortion_k2", 0.0)
        camera.distortion_p1 = data.get("distortion_p1", 0.0)
        camera.distortion_p2 = data.get("distortion_p2", 0.0)
        camera.distortion_k3 = data.get("distortion_k3", 0.0)

        resolution_data = data.get("resolution")
        if resolution_data is not None:
            camera._resolution = tuple(resolution_data)

        image_to_world_data = data.get("image_to_world")
        alignment_frame_version = int(
            data.get("alignment_frame_version", LEGACY_ALIGNMENT_FRAME_VERSION)
        )
        if image_to_world_data is not None:
            image_points = []
            world_points = []
            for entry in image_to_world_data:
                image_str = entry["image"].split(",")
                world_str = entry["world"].split(",")
                image_points.append(
                    (float(image_str[0].strip()), float(image_str[1].strip()))
                )
                world_points.append(
                    (float(world_str[0].strip()), float(world_str[1].strip()))
                )
            camera.image_to_world = (image_points, world_points)
            camera._alignment_frame_version = alignment_frame_version
        else:
            camera.image_to_world = None

        if data.get("alignment_date"):
            camera._alignment_date = _as_utc(
                datetime.fromisoformat(data["alignment_date"])
            )
        elif camera._image_to_world is not None:
            camera._alignment_date = datetime.now(tz=UTC)

        camera._camera_matrix_fx = data.get("camera_matrix_fx")
        camera._camera_matrix_fy = data.get("camera_matrix_fy")
        camera._camera_matrix_cx = data.get("camera_matrix_cx")
        camera._camera_matrix_cy = data.get("camera_matrix_cy")
        camera._calibration_rms = data.get("calibration_rms")
        if data.get("calibration_date"):
            camera._calibration_date = _as_utc(
                datetime.fromisoformat(data["calibration_date"])
            )
        elif any(
            v != 0.0
            for v in [
                camera._distortion_k1,
                camera._distortion_k2,
                camera._distortion_k3,
                camera._distortion_p1,
                camera._distortion_p2,
            ]
        ):
            camera._calibration_date = datetime.now(tz=UTC)
        if data.get("calibration_image_size"):
            camera._calibration_image_size = tuple(
                data["calibration_image_size"]
            )
        camera._calibration_frames_used = data.get("calibration_frames_used")

        camera.extra = extra
        return camera

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=4)

    @classmethod
    def from_json(cls, json_str: str):
        data = json.loads(json_str)
        return cls.from_dict(data)
