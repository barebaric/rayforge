"""Persisted settings for individual addons, owned by the application.

Every addon has a folder under the application's addon data directory.
Rayforge manages ``addon_config.yaml`` in that folder; the addon may
keep any other artifacts there and obtains the folder with
:func:`rayforge.config.get_addon_data_dir`. The location, file name,
YAML format, atomic replacement and backup copy of the config file are
the application's decision, so no addon has to carry its own file
handling for its settings.

An addon supplies the keys it uses and their defaults, reads them
through :meth:`AddonSettings.get`, and writes them through
:meth:`AddonSettings.update`::

    settings = AddonSettings("my_addon", {"enabled": True})
    if settings.get("enabled"):
        ...
    settings.update({"enabled": False})
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from ..config import get_addon_data_dir
from ..shared.util.atomic import atomic_write_yaml, load_yaml_with_backup

logger = logging.getLogger(__name__)

#: The file name Rayforge stores an addon's settings under.
ADDON_CONFIG_FILENAME = "addon_config.yaml"


def addon_config_path(addon_name: str) -> Path:
    """The core-managed config file in an addon's folder."""
    return get_addon_data_dir(addon_name) / ADDON_CONFIG_FILENAME


class AddonSettings:
    """The persisted settings of one addon.

    The store owns the file; the addon owns the meaning of the keys.
    Declared defaults are returned for keys that were never written, so
    a new key becomes visible to existing installations without a
    migration.

    Args:
        addon_name: The addon's canonical name from its manifest.
        defaults: The keys the addon uses and their default values.
        private: Write the file owner-only. Use it when the settings
            hold secrets such as API keys.
    """

    def __init__(
        self,
        addon_name: str,
        defaults: Mapping[str, Any] | None = None,
        private: bool = False,
    ) -> None:
        if not addon_name:
            raise ValueError("An addon settings store needs an addon name")
        self.addon_name = addon_name
        self._defaults = dict(defaults or {})
        self._private = private
        self._values: dict[str, Any] = {}
        self.reload()

    @property
    def path(self) -> Path:
        """The core-managed config file of this addon."""
        return addon_config_path(self.addon_name)

    def get(self, key: str, default: Any = None) -> Any:
        """The stored value, the declared default, or ``default``."""
        if key in self._values:
            return self._values[key]
        if key in self._defaults:
            return self._defaults[key]
        return default

    def as_dict(self) -> dict[str, Any]:
        """Every setting, with declared defaults for unwritten keys."""
        return {**self._defaults, **self._values}

    def set(self, key: str, value: Any) -> None:
        """Write one setting and save the file."""
        self.update({key: value})

    def update(self, values: Mapping[str, Any]) -> None:
        """Write several settings and save the file once."""
        self._values.update(values)
        self.save()

    def save(self) -> None:
        """Write the settings atomically, keeping the previous copy."""
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_yaml(path, self._values)
        if self._private:
            try:
                path.chmod(0o600)
            except OSError as error:
                logger.warning(
                    "Could not restrict permissions on %s: %s", path, error
                )

    def reload(self) -> None:
        """Read the file again, replacing values held in memory."""
        self._values = self._read()

    def _read(self) -> dict[str, Any]:
        path = self.path
        if not path.exists():
            return {}

        try:
            data, recovered = load_yaml_with_backup(path)
        except (OSError, yaml.YAMLError) as error:
            logger.warning(
                "Could not read settings for addon %r from %s: %s",
                self.addon_name,
                path,
                error,
            )
            return {}

        if recovered:
            logger.warning(
                "Recovered settings for addon %r from %s",
                self.addon_name,
                path.with_name(path.name + ".bak"),
            )
            self._quarantine(path)

        if data is None:
            return {}
        if not isinstance(data, dict):
            logger.warning(
                "Settings for addon %r in %s are not a mapping; "
                "using defaults",
                self.addon_name,
                path,
            )
            return {}
        return dict(data)

    def _quarantine(self, path: Path) -> None:
        """Moves an unreadable file aside so it stops shadowing the backup."""
        corrupt_path = path.with_name(path.name + ".corrupt")
        try:
            os.replace(path, corrupt_path)
        except OSError as error:
            logger.warning(
                "Could not move unreadable %s aside: %s", path, error
            )
