"""Conversion defaults for the depth map service.

The values are kept beside the service rather than in the addon's
connection settings: they describe how a depth map is rendered, not how
Rayforge Cloud is reached.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from rayforge.config import get_addon_data_dir

from ...settings import ADDON_NAME

logger = logging.getLogger(__name__)

SETTINGS_FILENAME = "depthmap.yaml"

#: The model library defaults to 504 px, which discards the surface
#: detail an engraving needs. 1024 is the measured sweet spot: 1536
#: costs roughly twice the time for no visible gain.
DEFAULT_PROCESS_RES = 1024

MIN_PROCESS_RES = 256
MAX_PROCESS_RES = 1536


@dataclass
class DepthMapSettings:
    process_res: int = DEFAULT_PROCESS_RES
    enhance: bool = True
    invert: bool = False
    clip_limit: float = 2.0

    def __post_init__(self) -> None:
        self.process_res = max(
            MIN_PROCESS_RES, min(MAX_PROCESS_RES, int(self.process_res))
        )
        self.enhance = bool(self.enhance)
        self.invert = bool(self.invert)
        self.clip_limit = float(self.clip_limit)

    @classmethod
    def from_dict(cls, data: dict) -> DepthMapSettings:
        known = set(cls.__dataclass_fields__)
        values = {k: v for k, v in (data or {}).items() if k in known}
        return cls(**values)

    @classmethod
    def from_params(cls, params: dict | None) -> DepthMapSettings:
        """Builds settings from one request's conversion options."""
        options = dict(params or {})
        settings = cls()
        if "process_res" in options:
            settings.process_res = int(options["process_res"])
        if "enhance" in options:
            settings.enhance = bool(options["enhance"])
        if "invert" in options:
            settings.invert = bool(options["invert"])
        if "clip_limit" in options:
            settings.clip_limit = float(options["clip_limit"])
        return settings

    def to_dict(self) -> dict:
        return asdict(self)


def _settings_path() -> Path:
    return get_addon_data_dir(ADDON_NAME) / SETTINGS_FILENAME


def _legacy_path() -> Path:
    """The addon's old combined settings file, before the split."""
    return get_addon_data_dir(ADDON_NAME) / "settings.yaml"


def load_depth_settings() -> DepthMapSettings:
    path = _settings_path()
    if path.exists():
        try:
            return DepthMapSettings.from_dict(yaml.safe_load(path.read_text()))
        except (yaml.YAMLError, OSError, TypeError, ValueError):
            logger.warning("Could not read %s; using defaults", path)
            return DepthMapSettings()

    legacy = _legacy_path()
    if not legacy.exists():
        return DepthMapSettings()
    try:
        return DepthMapSettings.from_dict(yaml.safe_load(legacy.read_text()))
    except (yaml.YAMLError, OSError, TypeError, ValueError):
        logger.warning("Could not read %s; using defaults", legacy)
        return DepthMapSettings()


def save_depth_settings(settings: DepthMapSettings) -> None:
    path = _settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(settings.to_dict(), sort_keys=False))
    try:
        path.chmod(0o600)
    except OSError:
        logger.debug("Could not restrict permissions on %s", path)
