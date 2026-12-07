"""Addon settings: server URL, API key, and conversion defaults.

Stored as YAML under the addon's own data directory rather than in the
main app config, because the key is a secret that belongs to this addon.
The file is created owner-only.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from rayforge.config import get_addon_data_dir

logger = logging.getLogger(__name__)

ADDON_NAME = "aicloud"
SETTINGS_FILENAME = "settings.yaml"

#: Lets a self-hosted instance be pointed at a local server without
#: editing the file.
SERVER_URL_ENV = "RAYFORGE_AICLOUD_URL"

DEFAULT_SERVER_URL = "https://ai.barebaric.com"

#: The model library defaults to 504 px, which discards the surface
#: detail an engraving needs. 1024 is the measured sweet spot: 1536
#: costs roughly twice the time for no visible gain.
DEFAULT_PROCESS_RES = 1024

MIN_PROCESS_RES = 256
MAX_PROCESS_RES = 1536

#: The store product a licence key is bought for. The server maps this
#: to a tier, so it must match the server's configuration.
DEFAULT_LICENSE_PRODUCT_ID = "aicloud-pro"

#: The purchase URL deliberately lives in the manifest, not here. It
#: describes the tier, Rayforge decides whether to offer an upgrade from
#: it, and a copy in the addon is one more place that can disagree.


@dataclass
class Settings:
    server_url: str = DEFAULT_SERVER_URL
    api_key: str = ""
    process_res: int = DEFAULT_PROCESS_RES
    enhance: bool = True
    invert: bool = False
    clip_limit: float = 2.0
    #: The store licence key. Kept locally and sent to the server to
    #: claim the tier; the server verifies it with the store and does
    #: not store it, so this file holds the only copy.
    license_key: str = ""
    license_product_id: str = DEFAULT_LICENSE_PRODUCT_ID
    #: Whether the first-run setup offer was already shown, so a
    #: dismissed offer is not repeated on every launch.
    activation_prompted: bool = False

    @property
    def configured(self) -> bool:
        return bool(self.server_url and self.api_key)

    @classmethod
    def from_dict(cls, data: dict) -> Settings:
        known = set(cls.__dataclass_fields__)
        values = {k: v for k, v in (data or {}).items() if k in known}
        settings = cls(**values)
        settings.process_res = max(
            MIN_PROCESS_RES, min(MAX_PROCESS_RES, int(settings.process_res))
        )
        return settings

    def to_dict(self) -> dict:
        return asdict(self)


def _settings_path() -> Path:
    return get_addon_data_dir(ADDON_NAME) / SETTINGS_FILENAME


def load_settings() -> Settings:
    path = _settings_path()
    settings = Settings()
    if path.exists():
        try:
            settings = Settings.from_dict(yaml.safe_load(path.read_text()))
        except (yaml.YAMLError, OSError, TypeError, ValueError):
            logger.warning("Could not read %s; using defaults", path)

    override = os.environ.get(SERVER_URL_ENV)
    if override:
        settings.server_url = override
    return settings


def save_settings(settings: Settings) -> None:
    path = _settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(settings.to_dict(), sort_keys=False))
    try:
        path.chmod(0o600)
    except OSError:
        logger.debug("Could not restrict permissions on %s", path)
