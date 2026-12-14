"""Addon settings: server URL, API key, and licence key.

The addon manager persists the values in the app-managed
``addon_config.yaml`` with owner-only permissions, because the API key
and licence key are secrets that belong to this addon.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field

from rayforge.core.addon_settings import AddonSettings

logger = logging.getLogger(__name__)

ADDON_NAME = "raycloud"

#: Lets a self-hosted instance be pointed at a local server without
#: editing the file.
SERVER_URL_ENV = "RAYFORGE_CLOUD_URL"

DEFAULT_SERVER_URL = "https://ai.barebaric.com"

#: The store product a licence key is bought for. The server maps this
#: to a tier, so it must match the server's configuration.
DEFAULT_LICENSE_PRODUCT_ID = "supporter"

#: The purchase URL deliberately lives in the manifest, not here. It
#: describes the tier, Rayforge decides whether to offer an upgrade from
#: it, and a copy in the addon is one more place that can disagree.

#: The keys the addon stores, with the values used before anything was
#: saved. Nested mutable defaults are left out on purpose: they belong
#: to the ``Settings`` instance, not to the shared defaults mapping.
DEFAULTS = {
    "server_url": DEFAULT_SERVER_URL,
    "api_key": "",
    "license_key": "",
    "license_product_id": DEFAULT_LICENSE_PRODUCT_ID,
    "assistant_consent_date": "",
}


@dataclass
class Settings:
    server_url: str = DEFAULT_SERVER_URL
    api_key: str = ""
    #: The store licence key. Kept locally and sent to the server to
    #: claim the tier; the server verifies it with the store and does
    #: not store it, so this file holds the only copy.
    license_key: str = ""
    license_product_id: str = DEFAULT_LICENSE_PRODUCT_ID
    #: When the assistant's first-use privacy notice was accepted.
    assistant_consent_date: str = ""
    #: Serialized settings for individual services, keyed by service name.
    service_settings: dict[str, dict] = field(default_factory=dict)

    @property
    def configured(self) -> bool:
        return bool(self.server_url and self.api_key)

    @classmethod
    def from_dict(cls, data: dict) -> Settings:
        known = set(cls.__dataclass_fields__)
        values = {k: v for k, v in (data or {}).items() if k in known}
        settings = cls(**values)
        if not isinstance(settings.service_settings, dict):
            settings.service_settings = {}
        # Older installs saved the previous product identifiers.
        if settings.license_product_id in {
            "pro",
            "raycloud-pro",
            "plus",
            "raycloud-plus",
        }:
            settings.license_product_id = DEFAULT_LICENSE_PRODUCT_ID
        return settings

    def to_dict(self) -> dict:
        return asdict(self)


def load_settings() -> Settings:
    store = AddonSettings(ADDON_NAME, DEFAULTS, private=True)
    settings = Settings.from_dict(store.as_dict())

    override = os.environ.get(SERVER_URL_ENV)
    if override:
        settings.server_url = override
    return settings


def save_settings(settings: Settings) -> None:
    AddonSettings(ADDON_NAME, DEFAULTS, private=True).update(
        settings.to_dict()
    )
