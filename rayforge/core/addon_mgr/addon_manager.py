import importlib.util
import io
import json
import logging
import os
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from collections.abc import Callable
from enum import Enum, auto
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    runtime_checkable,
)
from urllib.parse import quote, urlparse

import pluggy
import yaml
from blinker import Signal

from rayforge.shared.util.localized import register_addon_domain

from ... import __version__
from ...config import ADDON_REGISTRY_URL
from ...license import LicenseValidator
from ...shared.util.po_compiler import compile_po_to_mo, needs_compilation
from ...shared.util.versioning import (
    UnknownVersion,
    check_rayforge_compatibility,
    get_git_tag_version,
    is_newer_version,
    parse_requirement,
)
from ..addon_config import AddonConfig
from ..addon_config import AddonState as ConfigAddonState
from ..hooks import PLUGIN_API_VERSION
from ..registration import call_registration_hooks
from .activation import ActivationReason, ActivationRegistry
from .addon import (
    Addon,
    AddonAuthor,
    AddonMetadata,
    AddonProvides,
    AddonTier,
    AddonValidationError,
    VersionType,
)
from .unload import UnloadRegistry

if TYPE_CHECKING:
    from ...shared.tasker.manager import TaskManager

logger = logging.getLogger(__name__)

GITHUB_ZIP_URL = (
    "https://github.com/{owner}/{repo}/archive/refs/heads/main.zip"
)
GITHUB_TAG_ZIP_URL = (
    "https://github.com/{owner}/{repo}/archive/refs/tags/{tag}.zip"
)
GITHUB_TAGS_URL = "https://api.github.com/repos/{owner}/{repo}/tags?per_page=1"
GITLAB_ZIP_URL = (
    "https://gitlab.com/{owner}/{repo}/-/archive/main/{repo}-main.zip"
)
GITLAB_TAG_ZIP_URL = (
    "https://gitlab.com/{owner}/{repo}/-/archive/{tag}/{repo}-{tag}.zip"
)
GITLAB_TAGS_URL = (
    "https://gitlab.com/api/v4/projects/{encoded}"
    "/repository/tags?per_page=1&order_by=version"
)
GITEA_ZIP_URL = "https://{host}/{owner}/{repo}/archive/main.zip"
GITEA_TAG_ZIP_URL = "https://{host}/{owner}/{repo}/archive/{tag}.zip"
GITEA_TAGS_URL = "https://{host}/api/v1/repos/{owner}/{repo}/tags?limit=1"


@runtime_checkable
class AddonRegistry(Protocol):
    """Protocol for registries that support addon item cleanup."""

    def unregister_all_from_addon(self, addon_name: str) -> int:
        """
        Unregister all items registered by the named addon.

        Args:
            addon_name: The canonical name of the addon.

        Returns:
            The number of items unregistered.
        """
        ...


class AddonState(Enum):
    """Represents the state of an addon."""

    ENABLED = "enabled"
    DISABLED = "disabled"
    PENDING_UNLOAD = "pending_unload"
    LOAD_ERROR = "load_error"
    NOT_INSTALLED = "not_installed"
    INCOMPATIBLE = "incompatible"
    LICENSE_REQUIRED = "license_required"


class UpdateStatus(Enum):
    """Represents the installation status of an addon from the registry."""

    NOT_INSTALLED = auto()
    UPDATE_AVAILABLE = auto()
    UP_TO_DATE = auto()
    INCOMPATIBLE = auto()


class AddonManager:
    """
    Manages the lifecycle of Rayforge addons (install, load, list).
    """

    def __init__(
        self,
        addon_dirs: list[Path],
        install_dir: Path,
        plugin_mgr: pluggy.PluginManager,
        task_mgr: "TaskManager",
        addon_config: AddonConfig | None = None,
        is_job_active_callback: Callable[[], bool] | None = None,
        registries: dict[str, "AddonRegistry"] | None = None,
        license_validator: LicenseValidator | None = None,
        external_services_enabled: Callable[[], bool] | None = None,
    ):
        """
        Args:
            addon_dirs (List[Path]): Directories to scan for addons.
            install_dir (Path): Directory for installing new addons.
            plugin_mgr (pluggy.PluginManager): The core plugin manager
                instance for registration.
            task_mgr (TaskManager): Task manager for shared state access
                and worker pool restarts on configuration changes.
            addon_config (Optional[AddonConfig]): Addon state persistence
                manager. If None, addons will always be loaded.
            is_job_active_callback (Optional[Callable]): A callback that
                returns True if any job is currently active. Used to defer
                addon unloading until jobs complete.
            registries (Optional[Dict[str, AddonRegistry]]): Dict mapping
                hook parameter names to registry instances. Expected keys:
                'step_registry', 'widget_registry',
                'menu_registry', 'layout_registry'.
            license_validator (Optional[LicenseValidator]): License validator
                for checking paid addon licenses.
            external_services_enabled (Optional[Callable]): Returns whether
                remote addon and license services may be used.
        """
        self.addon_dirs = addon_dirs
        self.install_dir = install_dir
        self.plugin_mgr = plugin_mgr
        self.addon_config = addon_config
        self.is_job_active_callback = is_job_active_callback
        self.registries: dict[str, AddonRegistry] = registries or {}
        self._window: Any | None = None
        self.loaded_addons: dict[str, Addon] = {}
        self.incompatible_addons: dict[str, Addon] = {}
        self.disabled_addons: dict[str, Addon] = {}
        self.license_required_addons: dict[str, Addon] = {}
        self._pending_unloads: set[str] = set()
        self._load_errors: dict[str, str] = {}
        self._load_error_addons: dict[str, Addon] = {}
        self._last_install_error: str | None = None
        self._registry_cache: list[AddonMetadata] | None = None
        self._registry_cache_time: float = 0.0
        self._task_mgr = task_mgr
        self.license_validator = license_validator
        self._external_services_enabled = external_services_enabled or (
            lambda: True
        )

        self.addon_state_changed = Signal()

        if license_validator:
            license_validator.changed.connect(self._on_license_changed)

    def _on_license_changed(self, sender):
        for addon_name in list(self.license_required_addons.keys()):
            self.recheck_license(addon_name)

    def set_registries(self, registries: dict[str, AddonRegistry]):
        """
        Set the registries dict for addon cleanup.

        Args:
            registries: Dict mapping hook parameter names to registry
                instances. Expected keys: 'step_registry',
                'widget_registry', 'action_registry',
                'layout_registry'.
        """
        logger.debug(
            f"set_registries called with keys: {list(registries.keys())}"
        )
        self.registries = registries

    def set_window(self, window: Any):
        """
        Set the main window for registering actions.

        Args:
            window: The MainWindow instance for registering actions.
        """
        self._window = window

    def _parse_registry_dict(
        self, registry_data: dict[str, Any]
    ) -> list[AddonMetadata]:
        """Helper to parse the standard dictionary-based registry format."""
        addons = registry_data.get("addons", {})
        if not isinstance(addons, dict):
            logger.warning("Registry 'addons' key is not a dictionary.")
            return []

        result = []
        for addon_id, addon_data in addons.items():
            if not isinstance(addon_data, dict):
                logger.warning(
                    f"Registry entry for '{addon_id}' is not a dict."
                )
                continue
            try:
                meta = AddonMetadata.from_registry_entry(addon_id, addon_data)
                self._pick_compatible_version(meta)
                result.append(meta)
            except (
                AddonValidationError,
                ValueError,
                KeyError,
                TypeError,
            ) as e:
                logger.warning(
                    f"Failed to parse registry entry '{addon_id}': {e}"
                )
        return result

    @staticmethod
    def _pick_compatible_version(meta: AddonMetadata):
        """
        Update metadata to use the latest version whose api_version is
        compatible with this Rayforge build.

        If no compatible version is found, the metadata is left unchanged
        (pointing to the absolute latest, which will be marked
        incompatible downstream).
        """
        if not meta.version_entries:
            return

        for entry in meta.version_entries:
            api_ver = entry.get("api_version", 0)
            if not isinstance(api_ver, int) or api_ver > PLUGIN_API_VERSION:
                continue
            meta.version = str(entry.get("version", meta.version))
            meta.api_version = api_ver
            return

    def fetch_registry(self) -> list[AddonMetadata]:
        """
        Fetches and parses the addon registry from the remote repository.
        Returns a list of AddonMetadata objects.
        """
        if not self._external_services_enabled():
            logger.info("External addon services are disabled.")
            return []

        if yaml is None:
            logger.error("PyYAML is required to fetch the registry.")
            return []

        try:
            logger.info(f"Fetching registry from {ADDON_REGISTRY_URL}")
            with urllib.request.urlopen(
                ADDON_REGISTRY_URL, timeout=10
            ) as response:
                if response.status != 200:
                    logger.error(
                        f"Registry fetch failed: HTTP {response.status}"
                    )
                    return []
                data = response.read()
                parsed = yaml.safe_load(data)
        except (OSError, TimeoutError, ValueError, yaml.YAMLError) as e:
            logger.error(f"Failed to fetch or parse registry: {e}")
            return []

        result: list[AddonMetadata] = []
        if isinstance(parsed, list):
            for addon_data in parsed:
                addon_id = addon_data.get("name")
                if not addon_id:
                    logger.warning(
                        f"Skipping list-based registry entry without a "
                        f"'name': {addon_data}",
                    )
                    continue
                try:
                    meta = AddonMetadata.from_registry_entry(
                        addon_id, addon_data
                    )
                    self._pick_compatible_version(meta)
                    result.append(meta)
                except (
                    AddonValidationError,
                    ValueError,
                    KeyError,
                    TypeError,
                ) as e:
                    logger.warning(
                        "Failed to parse list-based registry entry '%s': %s",
                        addon_id,
                        e,
                    )
            return result

        if isinstance(parsed, dict):
            return self._parse_registry_dict(parsed)

        logger.warning(
            "Registry format is not a recognized list or dictionary."
        )
        return []

    def fetch_registry_cached(
        self, max_age_s: float = 300.0
    ) -> list[AddonMetadata]:
        """
        Returns the registry, reusing a recent successful fetch.

        Addon detail views call this for every addon the user inspects;
        the cache avoids re-downloading the registry each time. Failed
        fetches are not cached, so the next call retries.
        """
        now = time.monotonic()
        if (
            self._registry_cache is not None
            and now - self._registry_cache_time < max_age_s
        ):
            return self._registry_cache
        result = self.fetch_registry()
        if result:
            self._registry_cache = result
            self._registry_cache_time = now
        return result

    def get_installed_addon(self, addon_id: str) -> Addon | None:
        """
        Finds an installed addon by its canonical ID.

        Returns:
            The Addon object if found, otherwise None.
        """
        return (
            self.loaded_addons.get(addon_id)
            or self.disabled_addons.get(addon_id)
            or self.incompatible_addons.get(addon_id)
            or self.license_required_addons.get(addon_id)
        )

    def check_update_status(
        self, remote_meta: AddonMetadata
    ) -> tuple[UpdateStatus, str | None]:
        """
        Checks a remote addon against local installations.

        Returns:
            A tuple of (UpdateStatus, local_version_str).
        """
        installed_addon = self.get_installed_addon(remote_meta.name)
        if not installed_addon:
            return (UpdateStatus.NOT_INSTALLED, None)

        local_version = installed_addon.metadata.version
        if local_version is UnknownVersion:
            return (UpdateStatus.UP_TO_DATE, None)

        local_version_str: str | None = str(local_version)
        remote_version = remote_meta.version
        if remote_version is UnknownVersion:
            return (UpdateStatus.UP_TO_DATE, local_version_str)

        is_newer = is_newer_version(str(remote_version), str(local_version))

        if is_newer:
            return (UpdateStatus.UPDATE_AVAILABLE, local_version_str)
        return (UpdateStatus.UP_TO_DATE, local_version_str)

    def check_for_updates(self) -> list[tuple[Addon, AddonMetadata]]:
        """
        Compares all installed addons against the remote registry to find
        available updates.

        Returns:
            A list of tuples, where each tuple contains the locally installed
            Addon object and the remote AddonMetadata for the update.
        """
        logger.info("Checking for available addon updates...")
        try:
            remote_addons_list = self.fetch_registry()
            if not remote_addons_list:
                logger.warning(
                    "Could not fetch remote registry for update check."
                )
                return []
        except (OSError, TimeoutError, ValueError, yaml.YAMLError) as e:
            logger.error(f"Failed to fetch registry for update check: {e}")
            return []

        remote_addons = {addon.name: addon for addon in remote_addons_list}
        updates_available: list[tuple[Addon, AddonMetadata]] = []

        all_installed = list(self.loaded_addons.values()) + list(
            self.disabled_addons.values()
        )
        for installed_addon in all_installed:
            remote_meta = remote_addons.get(installed_addon.metadata.name)
            if not remote_meta:
                continue

            local_ver = installed_addon.metadata.version
            remote_ver = remote_meta.version
            if local_ver is UnknownVersion or remote_ver is UnknownVersion:
                continue

            if is_newer_version(str(remote_ver), str(local_ver)):
                logger.info(
                    f"Update found for '{installed_addon.metadata.name}': "
                    f"{local_ver} -> {remote_ver}"
                )
                updates_available.append((installed_addon, remote_meta))

        if not updates_available:
            logger.info("All installed addons are up to date.")

        return updates_available

    def load_addon_by_name(
        self, addon_name: str, worker_only: bool = False
    ) -> bool:
        """
        Load an addon by its canonical name.

        Searches addon directories for an addon with the given name
        and loads it if found.

        Args:
            addon_name: The canonical name of the addon to load.
            worker_only: If True, only load worker entry points
                (skip frontend to avoid pulling in GTK dependencies).

        Returns:
            True if the addon was loaded successfully, False otherwise.
        """
        for addon_dir in self.addon_dirs:
            if not addon_dir.exists():
                continue
            for child in addon_dir.iterdir():
                if not child.is_dir():
                    continue
                manifest_path = child / "rayforge-addon.yaml"
                if not manifest_path.exists():
                    continue
                try:
                    addon = Addon.load_from_directory(
                        child, version=UnknownVersion
                    )
                    if addon.metadata.name == addon_name:
                        self.load_addon(
                            child.resolve(), worker_only=worker_only
                        )
                        call_registration_hooks(
                            self.plugin_mgr, registries=self.registries
                        )
                        return addon_name in self.loaded_addons
                except Exception:
                    logger.debug(
                        "Skipping addon directory %s during search",
                        child,
                        exc_info=True,
                    )
                    continue
        logger.warning(f"Addon '{addon_name}' not found in addon directories")
        return False

    def load_installed_addons(self, worker_only: bool = False):
        """
        Scans the addon directories and loads valid addons.

        Addons are loaded in dependency order: each addon's manifest
        ``requires`` are loaded before it. An addon whose ``requires``
        references a name that is not installed is skipped (its
        dependency is unsatisfied).

        Args:
            worker_only: If True, only load worker entry points
                (skip frontend to avoid pulling in GTK dependencies).
        """
        discovered = self._discover_addons()
        for _name, addon_path, _req in self._order_by_requires(discovered):
            self.load_addon(addon_path, worker_only=worker_only)

    def _discover_addons(
        self,
    ) -> list[tuple[str | None, Path, list[str]]]:
        """
        Scan addon directories, returning ``(name, path, requires)``
        tuples in discovery order.

        The first directory to provide a given canonical name wins;
        later duplicates are skipped. Addons whose metadata cannot be
        parsed are included with ``name=None`` so that
        :meth:`load_addon` can still emit the detailed validation error.
        """
        discovered: list[tuple[str | None, Path, list[str]]] = []
        seen_names: set[str] = set()
        for addon_dir in self.addon_dirs:
            if not addon_dir.exists():
                if addon_dir == self.install_dir:
                    addon_dir.mkdir(parents=True, exist_ok=True)
                continue

            logger.info(f"Scanning for addons in {addon_dir}...")
            for child in sorted(addon_dir.iterdir()):
                if not child.is_dir():
                    continue
                try:
                    addon = Addon.load_from_directory(
                        child.resolve(), version=UnknownVersion
                    )
                    name = addon.metadata.name
                    requires = list(addon.metadata.requires)
                except (
                    AddonValidationError,
                    FileNotFoundError,
                    RuntimeError,
                ) as e:
                    logger.debug(
                        f"Could not pre-parse metadata for {child}: {e}"
                    )
                    discovered.append((None, child.resolve(), []))
                    continue
                if name in seen_names:
                    logger.debug(f"Skipping duplicate addon '{name}'")
                    continue
                seen_names.add(name)
                discovered.append((name, child.resolve(), requires))
        return discovered

    def _order_by_requires(
        self,
        discovered: list[tuple[str | None, Path, list[str]]],
    ) -> list[tuple[str | None, Path, list[str]]]:
        """
        Topologically sort discovered addons by ``requires``.

        Dependencies are emitted before dependents. Addons with an
        unsatisfied ``requires`` (a name not present among discovered
        addons) are dropped. Cycles are broken by falling back to
        discovery order (with a warning). Entries with ``name=None``
        (unparseable metadata) are appended at the end in discovery
        order so :meth:`load_addon` logs their error.
        """
        by_name = {
            name: (name, path, requires)
            for (name, path, requires) in discovered
            if name is not None
        }
        ordered: list[tuple[str | None, Path, list[str]]] = []
        state: dict[str, str] = {}

        def visit(name: str) -> bool:
            if name not in by_name:
                return False
            st = state.get(name)
            if st == "done":
                return True
            if st == "visiting":
                logger.warning(
                    f"Circular 'requires' dependency involving "
                    f"'{name}'; breaking the cycle."
                )
                return True
            state[name] = "visiting"
            _, path, requires = by_name[name]
            for dep in requires:
                if not visit(dep):
                    state.pop(name, None)
                    logger.warning(
                        f"Addon '{name}' requires '{dep}', which is not "
                        "installed; skipping."
                    )
                    return False
            state[name] = "done"
            ordered.append((name, path, requires))
            return True

        for name, _p, _r in discovered:
            if name is not None:
                visit(name)

        unnamed = [e for e in discovered if e[0] is None]
        return ordered + unnamed

    def load_addon(
        self,
        addon_path: Path,
        worker_only: bool = False,
        version: VersionType | None = None,
    ):
        """
        Loads a single addon from a directory.

        Args:
            addon_path: Path to the addon directory.
            worker_only: If True, only load worker entry points
                (skip frontend to avoid pulling in GTK dependencies).
            version: If provided, skip version resolution and use
                this version directly.
        """
        addon: Addon | None = None
        try:
            # 1. Load addon structure without resolving version yet to get
            # canonical name
            addon = Addon.load_from_directory(
                addon_path, version=UnknownVersion
            )
            addon_name = addon.metadata.name

            # 2. Resolve version using the proper addon_name
            is_builtin = not addon_path.is_relative_to(self.install_dir)
            if version is not None:
                resolved_version = version
            elif is_builtin:
                resolved_version = UnknownVersion
            else:
                resolved_version = None
                if self.addon_config:
                    resolved_version = self.addon_config.get_version(
                        addon_name
                    )

                if resolved_version is None:
                    try:
                        resolved_version = get_git_tag_version(addon_path)
                    except RuntimeError:
                        logger.warning(
                            f"No stored version for addon "
                            f"'{addon_name}' at {addon_path} "
                            "and no git tags found, "
                            "using UnknownVersion"
                        )
                        resolved_version = UnknownVersion
                        if resolved_version is UnknownVersion:
                            logger.warning(
                                f"No stored version for addon "
                                f"'{addon_name}' at {addon_path} "
                                "and no git tags found, "
                                "using UnknownVersion"
                            )

            addon.metadata.version = resolved_version

            # 3. Now completely validate the populated addon
            addon.validate()
            self._load_errors.pop(addon_name, None)
            self._load_error_addons.pop(addon_name, None)

            has_worker = addon.metadata.provides.worker is not None
            has_frontend = addon.metadata.provides.frontend is not None

            if not has_worker and not has_frontend:
                self.loaded_addons[addon_name] = addon
                logger.info(f"Loaded asset addon: {addon_name}")
                return

            if self.addon_config:
                state = self.addon_config.get_state(
                    addon_name,
                    default=addon.metadata.default_state,
                )
                if state == ConfigAddonState.DISABLED:
                    logger.info(
                        f"Addon '{addon_name}' is disabled, skipping load"
                    )
                    self.disabled_addons[addon_name] = addon
                    return

            if (
                self._check_version_compatibility(addon)
                != UpdateStatus.UP_TO_DATE
            ):
                logger.warning(
                    f"Addon '{addon_name}' is incompatible with "
                    "this version of Rayforge"
                )
                self.incompatible_addons[addon_name] = addon
                return

            allowed, message, purchase_url = self._check_license(addon)
            if not allowed:
                logger.info(
                    f"Addon '{addon_name}' requires license: {message}"
                )
                addon.license_message = message
                addon.purchase_url = purchase_url
                self.license_required_addons[addon_name] = addon
                return

            self.compile_translations(addon_path)

            locale_dir = addon_path / "locale"
            if not locale_dir.is_dir():
                locale_dir = addon_path / "locales"
            if locale_dir.is_dir():
                register_addon_domain(addon_name, locale_dir)

            self._import_and_register(addon, addon.metadata.provides.worker)
            if not worker_only:
                self._import_and_register(
                    addon, addon.metadata.provides.frontend
                )

            version_str = (
                "(builtin)"
                if addon.metadata.version is UnknownVersion
                else str(addon.metadata.version)
            )
            logger.info(f"Loaded addon: {addon_name} {version_str}")

        except (AddonValidationError, FileNotFoundError) as e:
            logger.warning(f"Skipping invalid addon at {addon_path}: {e}")
            self._record_load_error(addon_path, addon, str(e))
        except Exception as e:
            logger.exception(f"Failed to load addon at {addon_path}")
            self._record_load_error(addon_path, addon, str(e))

    def _record_load_error(
        self, addon_path: Path, addon: Addon | None, error_message: str
    ) -> None:
        """
        Record a load failure so that the addon shows up in the
        addons list together with its error message.

        When the addon's metadata cannot be parsed, a placeholder
        Addon is recorded under the directory name instead.
        """
        if addon is None:
            addon = self._create_placeholder_addon(addon_path)
        name = addon.metadata.name
        self._load_errors[name] = error_message
        self._load_error_addons[name] = addon

    @staticmethod
    def _create_placeholder_addon(addon_path: Path) -> Addon:
        """
        Create a minimal Addon for a directory whose metadata cannot
        be parsed, so that its load error can still be listed.
        """
        metadata = AddonMetadata(
            name=addon_path.name,
            description="",
            version=UnknownVersion,
            depends=[],
            author=AddonAuthor(name="", email=""),
            provides=AddonProvides(),
        )
        return Addon(path=addon_path, metadata=metadata)

    def _check_version_compatibility(self, addon: Addon):
        """
        Checks if addon's dependencies are compatible.
        Returns UpdateStatus.UP_TO_DATE if compatible, INCOMPATIBLE otherwise.
        """
        current_version = __version__
        if not current_version:
            logger.warning("Could not determine current rayforge version")
            return UpdateStatus.UP_TO_DATE

        if check_rayforge_compatibility(
            addon.metadata.depends, current_version
        ):
            return UpdateStatus.UP_TO_DATE
        return UpdateStatus.INCOMPATIBLE

    def _check_license(self, addon: Addon) -> tuple[bool, str, str]:
        """
        Check if addon requires and has valid license.

        A tiered addon always loads: its default tier is the one that
        needs no purchase, and the addon decides for itself what the
        higher tiers unlock. Blocking it here would make the free mode
        unreachable.

        Returns:
            Tuple of (is_allowed, message, purchase_url)
        """
        if not self.license_validator:
            return True, "", ""

        license_config = addon.metadata.license

        if not license_config or not license_config.required:
            return True, "", ""

        if license_config.has_tiers:
            return True, "", ""

        return self.license_validator.check_license(
            addon.metadata.name, license_config.to_dict()
        )

    def get_active_tier(self, addon_name: str) -> str:
        """
        The tier an addon is currently at.

        Returns the highest declared tier whose licence validates, so a
        user holding two licences gets the better one. Falls back to the
        addon's default tier, and to an empty string for an addon that
        declares no tiers at all.

        This is a client-side answer read from a local manifest. It may
        drive UI affordances, but anything a server delivers must be
        gated by that server: a patched client can claim any tier.
        """
        addon = (
            self.loaded_addons.get(addon_name)
            or self.disabled_addons.get(addon_name)
            or self.license_required_addons.get(addon_name)
        )
        if addon is None:
            return ""

        license_config = addon.metadata.license
        if not license_config or not license_config.has_tiers:
            return ""

        default = license_config.default_tier
        default_id = default.id if default else ""

        validator = self.license_validator
        if validator is None:
            return default_id

        active_id = default_id
        active_rank = 0
        for rank, tier in enumerate(license_config.tiers):
            if rank <= active_rank:
                continue
            config = tier.as_license_config()
            if not any(config.values()):
                continue
            allowed, _, _ = validator.check_license(
                addon_name, {**config, "required": True}
            )
            if allowed:
                active_id = tier.id
                active_rank = rank

        return active_id

    def get_tier(self, addon_name: str, tier_id: str) -> "AddonTier | None":
        """Looks up one of an addon's declared tiers by id."""
        addon = self.loaded_addons.get(addon_name) or self.disabled_addons.get(
            addon_name
        )
        if addon is None or not addon.metadata.license:
            return None
        for tier in addon.metadata.license.tiers:
            if tier.id == tier_id:
                return tier
        return None

    def get_upgrade_tier(self, addon_name: str) -> AddonTier | None:
        """The tier a user at the current level could buy next.

        Returns the cheapest not-yet-held tier that has somewhere to
        send the user, or None when there is nothing to offer — either
        because the addon declares no tiers, the user already holds the
        highest one, or no tier is purchasable yet.

        This is the single place the UI asks "is there an upgrade?",
        so an addon with an empty ``purchase_url`` shows no purchase
        affordance anywhere, without every caller repeating the check.
        """
        addon = (
            self.loaded_addons.get(addon_name)
            or self.disabled_addons.get(addon_name)
            or self.license_required_addons.get(addon_name)
        )
        if addon is None or not addon.metadata.license:
            return None

        tiers: list[AddonTier] = addon.metadata.license.tiers
        current_id = self.get_active_tier(addon_name)
        current_rank = 0
        for rank, tier in enumerate(tiers):
            if tier.id == current_id:
                current_rank = rank
                break

        for tier in tiers[current_rank + 1 :]:
            if tier.can_be_purchased:
                return tier
        return None

    def _import_and_register(self, addon: Addon, entry_point: str | None):
        """
        Imports the module specified by entry_point and registers it.

        Args:
            addon: The addon to load.
            entry_point: Entry point string like 'module.submodule',
                         or None to skip.
        """
        if not entry_point:
            return

        name = addon.metadata.name

        # Module name logic: "rayforge_addons.<ADDON_NAME>.<ENTRY_POINT>"
        # Example:
        # 1. rayforge_addons
        # 2. laser_essentials (addon name)
        # 3. laser_essentials.worker (inner python structure)
        module_name = f"rayforge_addons.{name}.{entry_point}"

        module_path = self._resolve_entry_point_path(
            entry_point, addon.root_path
        )
        if not module_path:
            error_msg = f"Entry point {entry_point} not found for {name}."
            logger.error(error_msg)
            self._load_errors[name] = error_msg
            return

        try:
            self._ensure_parent_modules(
                module_name, addon.root_path, entry_point
            )

            spec = importlib.util.spec_from_file_location(
                module_name, module_path
            )
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)
                logger.debug(
                    f"Registering module {module_name} with plugin_mgr"
                )
                self.plugin_mgr.register(module)
                self.loaded_addons[name] = addon
                if name in self._load_errors:
                    del self._load_errors[name]
                if name in self._load_error_addons:
                    del self._load_error_addons[name]
        except Exception as e:  # noqa: BLE001 - addon import boundary
            error_msg = str(e)
            logger.error(f"Error importing addon {name}: {e}")
            self._load_errors[name] = error_msg
            self._load_error_addons[name] = addon

    def _ensure_parent_modules(
        self, module_name: str, root_path: Path, entry_point: str
    ):
        """
        Ensure parent modules exist in sys.modules for relative imports.

        The module structure is:
        rayforge_addons.<ADDON_ID>.<ENTRY_POINT_PARTS...>

        We need to ensure all intermediates exist.
        """
        import types

        # 1. Ensure root 'rayforge_addons'
        if "rayforge_addons" not in sys.modules:
            ns = types.ModuleType("rayforge_addons")
            ns.__path__ = []
            ns.__package__ = "rayforge_addons"
            sys.modules["rayforge_addons"] = ns

        parts = module_name.split(".")
        # parts[0] is rayforge_addons
        # parts[1] is ADDON_ID (e.g. laser_essentials)
        # parts[2:] are the rest

        if len(parts) > 1:
            addon_id = parts[1]
            addon_ns = f"rayforge_addons.{addon_id}"

            # 2. Ensure addon namespace
            if addon_ns not in sys.modules:
                ns = types.ModuleType(addon_ns)
                ns.__path__ = [str(root_path)]
                ns.__package__ = addon_ns
                sys.modules[addon_ns] = ns

            current_ns = addon_ns
            current_path = root_path

            # 3. Walk down entry point parts
            # entry_point = "pkg.sub.mod"
            #   -> parts are [rayforge_addons, ID, pkg, sub, mod]
            # inner_parts are [pkg, sub, mod]
            inner_parts = parts[2:]

            # Iterate up to the second to last part (creating parent packages)
            for i in range(len(inner_parts) - 1):
                pkg_name = inner_parts[i]
                full_pkg_name = f"{current_ns}.{pkg_name}"
                current_path = current_path / pkg_name

                if full_pkg_name not in sys.modules:
                    init_file = current_path / "__init__.py"
                    if init_file.exists():
                        spec = importlib.util.spec_from_file_location(
                            full_pkg_name, init_file
                        )
                        if spec and spec.loader:
                            pkg_module = importlib.util.module_from_spec(spec)
                            sys.modules[full_pkg_name] = pkg_module
                            spec.loader.exec_module(pkg_module)
                    else:
                        ns = types.ModuleType(full_pkg_name)
                        ns.__path__ = [str(current_path)]
                        ns.__package__ = full_pkg_name
                        sys.modules[full_pkg_name] = ns

                current_ns = full_pkg_name

    def _resolve_entry_point_path(
        self, entry_point: str, root_path: Path
    ) -> Path | None:
        """
        Resolve a module path to a file path.

        Args:
            entry_point: Module path like 'my_addon.plugin'
            root_path: The addon root directory.

        Returns:
            Path to the module file, or None if not found.
        """
        module_path = root_path / entry_point.replace(".", "/")
        if module_path.is_dir():
            module_path = module_path / "__init__.py"
        else:
            module_path = module_path.with_suffix(".py")

        if not module_path.exists():
            return None
        return module_path

    def compile_translations(
        self, addon_path: Path, force: bool = False
    ) -> int:
        """
        Compile .po files to .mo files in an addon's locales directory.

        This is called automatically when an addon is installed or loaded.
        It finds all .po files under <addon>/locales/ and compiles them to .mo
        files in the corresponding LC_MESSAGES directories. By default, it only
        compiles if the .mo file is missing or outdated.

        Args:
            addon_path: Path to the installed addon directory.
            force: If True, always compile even if .mo exists and is
                up to date.

        Returns:
            The number of .mo files compiled.
        """
        locales_dir = addon_path / "locales"
        if not locales_dir.exists():
            locales_dir = addon_path / "locale"
        if not locales_dir.exists():
            return 0

        compiled_count = 0
        for po_file in locales_dir.rglob("*.po"):
            mo_file = po_file.with_suffix(".mo")
            if (
                force
                or needs_compilation(po_file, mo_file)
                and compile_po_to_mo(po_file, mo_file)
            ):
                compiled_count += 1
                logger.debug(f"Compiled {po_file} -> {mo_file}")

        if compiled_count > 0:
            logger.info(f"Compiled {compiled_count} translation file(s)")
        return compiled_count

    @staticmethod
    def _import_git():
        if os.environ.get("RAYFORGE_NOGIT"):
            raise ImportError("RAYFORGE_NOGIT is set")
        import git

        assert git is not None

    def _fetch_addon_source(self, git_url: str, dest: Path) -> bool:
        """
        Download addon source to a staging directory.

        Uses git clone when GitPython is available, otherwise falls
        back to downloading a zip archive. If the clone fails, the
        zip download is tried as well. Returns True on success.
        """
        try:
            self._import_git()
        except ImportError:
            logger.info("GitPython not available, trying zip download...")
            return self._download_addon_zip(git_url, dest)

        from git import Repo
        from git.exc import GitError

        logger.info(f"Cloning {git_url} to staging area...")
        try:
            Repo.clone_from(git_url, dest)
            logger.info(f"Successfully cloned {git_url}")
            return True
        except GitError as e:
            logger.warning(f"Git clone failed: {e}")
            logger.info("Falling back to zip download...")
            self._cleanup_directory(dest)
            return self._download_addon_zip(git_url, dest)

    def _resolve_addon_version(
        self, staging_path: Path, git_url: str | None = None
    ) -> VersionType:
        """
        Determine the version of an addon in a staging directory.

        Tries git tags first (when GitPython is available), then
        falls back to querying the remote tag API, then to the
        version field in the manifest.
        """
        try:
            self._import_git()
        except ImportError:
            logger.info("GitPython not available for version resolution")
            if git_url:
                remote = self._get_remote_tag_version(git_url)
                if remote:
                    logger.info(f"Using remote tag version: {remote}")
                    return remote
            version = self._version_from_manifest(staging_path)
            if version:
                logger.info(f"Using manifest version: {version}")
            else:
                logger.info("Version unknown, no source available")
            return version or UnknownVersion

        try:
            version = get_git_tag_version(staging_path)
            logger.info(f"Using git tag version: {version}")
            return version
        except RuntimeError:
            logger.debug("No git tag version found")
        version = self._version_from_manifest(staging_path) or UnknownVersion
        logger.info(f"Using manifest version: {version}")
        return version

    def _finalize_addon_install(
        self,
        addon: Addon,
        git_url: str,
        addon_id: str | None,
    ) -> Path:
        """
        Copy validated addon from staging to the install directory
        and register it with the manager.

        Returns the final installation path.
        """
        addon_name = addon.metadata.name
        version = addon.metadata.version
        install_dir_name = addon_id or self._extract_repo_name(git_url)
        final_path = self.install_dir / install_dir_name
        logger.info(
            f"Finalizing install of '{addon_name}' v{version} to {final_path}"
        )

        if final_path.exists():
            logger.info(f"Upgrading existing addon at {final_path}")
            self.uninstall_addon(addon_name)

        shutil.copytree(addon.root_path, final_path, dirs_exist_ok=True)
        self.compile_translations(final_path, force=True)

        if self.addon_config and version is not UnknownVersion:
            self.addon_config.set_version(addon_name, str(version))

        logger.info(f"Successfully installed addon to {final_path}")
        self.load_addon(final_path, version=version)
        call_registration_hooks(self.plugin_mgr, registries=self.registries)
        logger.info(f"Addon '{addon_name}' fully loaded and registered")
        return final_path

    def install_addon(
        self, git_url: str, addon_id: str | None = None
    ) -> Path | None:
        """
        Install an addon from a remote Git repository.

        Falls back to downloading a zip archive if GitPython is not
        available.

        Args:
            git_url (str): The URL of the repository to clone.
            addon_id (Optional[str]): The canonical ID for the addon,
                provided by the registry. If None, it's derived from
                the URL (for manual installs).
        """
        if not self._external_services_enabled():
            logger.info("External addon services are disabled.")
            return None

        logger.info(
            f"install_addon called: git_url={git_url}, addon_id={addon_id}"
        )
        self._last_install_error = None
        result: Path | None = None
        with tempfile.TemporaryDirectory(
            ignore_cleanup_errors=True
        ) as temp_dir:
            temp_path = Path(temp_dir)

            if not self._fetch_addon_source(git_url, temp_path):
                logger.error("Failed to fetch addon source, aborting install")
                return None

            version = self._resolve_addon_version(temp_path, git_url)
            logger.info(f"Resolved addon version: {version}")

            try:
                logger.info("Validating addon structure and code safety...")
                addon = Addon.load_from_directory(temp_path, version=version)
                addon.validate()
                logger.info("Validation passed.")
                result = self._finalize_addon_install(addon, git_url, addon_id)
            except AddonValidationError as e:
                logger.error(f"Addon validation failed: {e}")
                self._last_install_error = str(e)
                return None
            except Exception as e:
                logger.exception("Installation failed")
                self._last_install_error = f"{type(e).__name__}: {e}"
                return None

        logger.info(f"install_addon returning: {result}")
        return result

    def get_last_install_error(self) -> str | None:
        """
        Return the error message from the most recent install_addon
        call, or None if it succeeded or failed without detail.
        """
        return self._last_install_error

    def uninstall_addon(self, addon_name: str) -> bool:
        """
        Deletes the addon directory and unloads the module.
        """
        addon = (
            self.loaded_addons.get(addon_name)
            or self.incompatible_addons.get(addon_name)
            or self.disabled_addons.get(addon_name)
            or self.license_required_addons.get(addon_name)
            or self._load_error_addons.get(addon_name)
        )
        if not addon:
            logger.warning(
                f"Attempted to uninstall unknown or already "
                f"uninstalled addon: {addon_name}"
            )
            # Fallback: scan install_dir for matching addon
            for child in self.install_dir.iterdir():
                if not child.is_dir():
                    continue
                matched = False
                try:
                    temp_addon = Addon.load_from_directory(
                        child, version=UnknownVersion
                    )
                    matched = temp_addon.metadata.name == addon_name
                except (
                    AddonValidationError,
                    FileNotFoundError,
                    RuntimeError,
                    OSError,
                ) as e:
                    logger.warning(
                        f"Skipping directory {child} during uninstall "
                        f"scan: {e}"
                    )
                if matched or child.name == addon_name:
                    self._cleanup_directory(child)
                    return True
            return False

        addon_path = addon.root_path

        try:
            if addon_path.exists() and addon_path.is_dir():
                self._cleanup_directory(addon_path)
                logger.info(f"Uninstalled addon at {addon_path}")

            # Robust unloading: Find all modules loaded from this addon's
            # directory
            # This handles any module structure (old style or new style)
            addon_path_str = str(addon_path.resolve())
            modules_to_unload = []
            for name, module in list(sys.modules.items()):
                if not hasattr(module, "__file__") or not module.__file__:
                    continue
                try:
                    # Resolve to absolute path to match
                    mod_path = str(Path(module.__file__).resolve())
                    if mod_path.startswith(addon_path_str):
                        modules_to_unload.append(name)
                except OSError:
                    logger.warning(
                        f"Could not resolve path for module {name}, "
                        "skipping unload."
                    )

            for module_name in modules_to_unload:
                module = sys.modules.get(module_name)
                if module:
                    try:
                        self.plugin_mgr.unregister(module)
                    except (ValueError, AssertionError):
                        pass  # plugin was not registered
                    del sys.modules[module_name]
                    logger.info(f"Unloaded module: {module_name}")

            self._unregister_addon_items(addon_name)

            if addon_name in self.loaded_addons:
                del self.loaded_addons[addon_name]
            if addon_name in self.incompatible_addons:
                del self.incompatible_addons[addon_name]
            if addon_name in self.disabled_addons:
                del self.disabled_addons[addon_name]
            if addon_name in self.license_required_addons:
                del self.license_required_addons[addon_name]
            if addon_name in self._load_errors:
                del self._load_errors[addon_name]
            if addon_name in self._load_error_addons:
                del self._load_error_addons[addon_name]
            self._pending_unloads.discard(addon_name)

            if self.addon_config:
                self.addon_config.remove_state(addon_name)

            return True

        except Exception as e:  # noqa: BLE001 - best-effort uninstall
            logger.error(f"Failed to uninstall {addon_name}: {e}")
            return False

    @staticmethod
    def _parse_git_url(
        git_url: str,
    ) -> tuple[str, str, str] | None:
        """
        Extract (host, owner, repo) from an HTTPS git URL.

        Returns None for non-HTTP URLs or malformed paths.
        """
        parsed = urlparse(git_url)
        if parsed.scheme not in ("http", "https") or not parsed.path:
            return None
        if not parsed.hostname:
            return None
        path = parsed.path.rstrip("/")
        path = path.removesuffix(".git")
        parts = path.strip("/").split("/")
        if len(parts) < 2:
            return None
        return parsed.hostname, parts[0], parts[1]

    def _get_remote_tag_version(self, git_url: str) -> str | None:
        """
        Query the platform REST API for the latest tag.

        Supports GitHub, GitLab, and Gitea. Returns the tag name
        (without 'v' prefix) or None if no tags are found.
        """
        parsed = self._parse_git_url(git_url)
        if parsed is None:
            return None
        host, owner, repo = parsed
        if host == "github.com":
            api_url = GITHUB_TAGS_URL.format(owner=owner, repo=repo)
        elif host == "gitlab.com":
            encoded = quote(f"{owner}/{repo}", safe="")
            api_url = GITLAB_TAGS_URL.format(encoded=encoded)
        else:
            api_url = GITEA_TAGS_URL.format(host=host, owner=owner, repo=repo)
        try:
            req = urllib.request.Request(
                api_url, headers={"Accept": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status != 200:
                    return None
                tags = json.loads(resp.read())
        except (OSError, TimeoutError, ValueError) as e:
            logger.debug(f"Remote tag lookup failed for {git_url}: {e}")
            return None
        if not tags or not isinstance(tags, list):
            return None
        name = tags[0].get("name", "")
        name = name.removeprefix("v")
        return name or None

    @staticmethod
    def _git_url_to_zip(git_url: str) -> str | None:
        """Convert a git repository URL to a downloadable zip URL."""
        parsed = AddonManager._parse_git_url(git_url)
        if parsed is None:
            return None
        host, owner, repo = parsed
        if host == "github.com":
            return GITHUB_ZIP_URL.format(owner=owner, repo=repo)
        if host == "gitlab.com":
            return GITLAB_ZIP_URL.format(owner=owner, repo=repo)
        return GITEA_ZIP_URL.format(host=host, owner=owner, repo=repo)

    @staticmethod
    def _version_from_manifest(addon_path: Path) -> str | None:
        """Read the version field from rayforge-addon.yaml."""
        manifest = addon_path / "rayforge-addon.yaml"
        if manifest.exists():
            try:
                data = yaml.safe_load(manifest.read_text())
                v = data.get("version") if isinstance(data, dict) else None
                return str(v) if v else None
            except yaml.YAMLError:
                pass
        return None

    @staticmethod
    def _fetch_zip_data(zip_url: str) -> io.BytesIO | None:
        """Download a zip archive from a URL. Returns None on failure."""
        try:
            with urllib.request.urlopen(zip_url, timeout=30) as resp:
                if resp.status != 200:
                    logger.error(f"Zip download failed: HTTP {resp.status}")
                    return None
                return io.BytesIO(resp.read())
        except (OSError, TimeoutError) as e:
            logger.error(f"Zip download failed: {e}")
            return None

    @staticmethod
    def _extract_zip_archive(data: io.BytesIO, dest: Path) -> bool:
        """
        Extract a zip archive, stripping the top-level directory.

        Handles the common case where GitHub/GitLab zips wrap
        everything in a "repo-branch/" prefix.
        """
        try:
            with zipfile.ZipFile(data) as zf:
                names = zf.namelist()
                if not names:
                    logger.error("Downloaded zip archive is empty")
                    return False
                prefix = names[0].split("/")[0] + "/"
                for member in zf.infolist():
                    if member.filename.startswith(prefix):
                        member.filename = member.filename[len(prefix) :]
                        if member.filename:
                            zf.extract(member, dest)
                return True
        except zipfile.BadZipFile as e:
            logger.error(f"Downloaded file is not a valid zip: {e}")
            return False

    def _download_addon_zip(self, git_url: str, dest: Path) -> bool:
        """Download a repository as a zip archive and extract to dest."""
        zip_url = self._git_url_to_zip(git_url)
        if not zip_url:
            logger.error(f"Cannot convert URL to zip download: {git_url}")
            return False

        data = self._fetch_zip_data(zip_url)
        if data is None:
            return False
        logger.info(f"Successfully downloaded {zip_url}")

        result = self._extract_zip_archive(data, dest)
        if result:
            logger.info(f"Successfully extracted {zip_url}")
        return result

    def _extract_repo_name(self, git_url: str) -> str:
        """
        Extract the repository name from a Git URL.
        """
        parsed = urlparse(git_url)
        path = parsed.path
        repo_name = path.rstrip("/").split("/")[-1]
        repo_name = repo_name.removesuffix(".git")
        return repo_name

    def _cleanup_directory(self, addon_path: Path):
        """
        Clean up a directory.
        """
        try:
            if addon_path.exists():
                shutil.rmtree(addon_path)
                logger.debug(f"Cleaned up directory: {addon_path}")
        except OSError as e:
            logger.error(f"Failed to clean up {addon_path}: {e}")

    def enable_addon(self, addon_name: str) -> bool:
        """
        Enable an addon. Returns True if successful.

        The addon will be loaded on the next application start or when
        load_addon is called explicitly.
        """
        if not self.addon_config:
            logger.warning("Cannot enable addon: addon_config not configured")
            return False

        addon = self.disabled_addons.get(addon_name)
        if not addon:
            logger.warning(f"Cannot enable addon: '{addon_name}' not found")
            return False

        self.addon_config.set_state(addon_name, ConfigAddonState.ENABLED)
        del self.disabled_addons[addon_name]

        if self._check_version_compatibility(addon) != UpdateStatus.UP_TO_DATE:
            self.incompatible_addons[addon_name] = addon
            logger.info(f"Addon '{addon_name}' enabled but is incompatible")
        else:
            self._import_and_register(addon, addon.metadata.provides.worker)
            self._import_and_register(addon, addon.metadata.provides.frontend)
            call_registration_hooks(
                self.plugin_mgr, registries=self.registries
            )
            logger.info(f"Addon '{addon_name}' enabled and loaded")
            self.activate_addon(addon_name, ActivationReason.ENABLED)

        self.addon_state_changed.send(self, addon_name=addon_name)
        return True

    def activate_addon(
        self, addon_name: str, reason: ActivationReason
    ) -> bool:
        """Runs an addon's activation callback, if it registered one.

        Kept separate so every path that makes an addon effective —
        startup, enable, and a licence change — uses the same dispatch
        and reports the same tier.
        """
        registry = self.registries.get("activation_registry")
        if not isinstance(registry, ActivationRegistry):
            return False
        return registry.run(
            addon_name, reason, tier=self.get_active_tier(addon_name)
        )

    def disable_addon(self, addon_name: str) -> bool:
        """
        Disable an addon. Returns True if immediate, False if deferred.

        If jobs are active, the addon is marked for deferred unload and
        will be unloaded when complete_pending_unloads() is called.
        """
        if not self.addon_config:
            logger.warning("Cannot disable addon: addon_config not configured")
            return False

        addon = self.loaded_addons.get(addon_name)
        if not addon:
            logger.warning(f"Cannot disable addon: '{addon_name}' not loaded")
            return False

        if self.is_job_active_callback and self.is_job_active_callback():
            logger.info(
                f"Jobs active, deferring unload of addon '{addon_name}'"
            )
            self._pending_unloads.add(addon_name)
            self.addon_config.set_state(addon_name, ConfigAddonState.DISABLED)
            return False

        self._do_unload_addon(addon_name, addon)
        self.addon_state_changed.send(self, addon_name=addon_name)
        return True

    def _do_unload_addon(self, addon_name: str, addon: Addon):
        """Perform the actual unload of an addon."""
        if self.addon_config:
            self.addon_config.set_state(addon_name, ConfigAddonState.DISABLED)

        # Robust unloading: Find all modules loaded from this addon's directory
        # This handles any module structure (old style or new style)
        addon_path_str = str(addon.root_path.resolve())
        modules_to_unload = []
        for name, module in list(sys.modules.items()):
            if not hasattr(module, "__file__") or not module.__file__:
                continue
            try:
                mod_path = str(Path(module.__file__).resolve())
                if mod_path.startswith(addon_path_str):
                    modules_to_unload.append(name)
            except OSError:
                logger.warning(
                    f"Could not resolve path for module {name}, "
                    "skipping unload."
                )

        self._call_on_unload(addon_name)

        for module_name in modules_to_unload:
            module = sys.modules.get(module_name)
            if module:
                try:
                    registered = self.plugin_mgr.get_plugin(module_name)
                    if registered is not None:
                        self.plugin_mgr.unregister(registered)
                except (TypeError, AttributeError, ValueError, AssertionError):
                    pass
                del sys.modules[module_name]
                logger.debug(f"Unloaded module: {module_name}")

        self._unregister_addon_items(addon_name)

        del self.loaded_addons[addon_name]
        self.disabled_addons[addon_name] = addon
        self._pending_unloads.discard(addon_name)
        logger.info(f"Addon '{addon_name}' disabled")

    def _call_on_unload(self, addon_name: str) -> None:
        """Runs only the disabled addon's unload callback.

        The addon registered it through the ``register_unloads`` hook;
        teardown is dispatched by name because a pluggy hook broadcasts
        to every plugin, and disabling one addon must not tear down any
        other.
        """
        registry = self.registries.get("unload_registry")
        if not isinstance(registry, UnloadRegistry):
            return
        if registry.run(addon_name):
            logger.debug("Ran the unload callback for addon %r", addon_name)

    def _unregister_addon_items(self, addon_name: str):
        """Unregister all items registered by an addon."""
        for name, registry in self.registries.items():
            count = registry.unregister_all_from_addon(addon_name)
            if count:
                logger.debug(
                    f"Unregistered {count} items from {name} for {addon_name}"
                )

    def complete_pending_unloads(self) -> list[str]:
        """
        Complete any pending addon unloads.

        Should be called when jobs finish to unload addons that were
        disabled while jobs were active.

        Returns:
            List of addon names that were unloaded.
        """
        if not self._pending_unloads:
            return []

        unloaded = []
        for addon_name in list(self._pending_unloads):
            addon = self.loaded_addons.get(addon_name)
            if addon:
                self._do_unload_addon(addon_name, addon)
                unloaded.append(addon_name)

        return unloaded

    def has_pending_unloads(self) -> bool:
        """Check if there are addons waiting to be unloaded."""
        return len(self._pending_unloads) > 0

    def get_pending_unloads(self) -> set[str]:
        """Get the set of addon names pending unload."""
        return self._pending_unloads.copy()

    def is_addon_enabled(self, addon_name: str) -> bool:
        """Check if an addon is currently enabled and loaded."""
        return addon_name in self.loaded_addons

    def get_addon_state(self, addon_name: str) -> str:
        """
        Get the current state of an addon.

        Returns one of: 'enabled', 'disabled', 'pending_unload',
        'load_error', 'incompatible', 'license_required', 'not_installed'
        """
        if addon_name in self._pending_unloads:
            return AddonState.PENDING_UNLOAD.value
        if addon_name in self._load_errors:
            return AddonState.LOAD_ERROR.value
        if addon_name in self.loaded_addons:
            return AddonState.ENABLED.value
        if addon_name in self.disabled_addons:
            return AddonState.DISABLED.value
        if addon_name in self.incompatible_addons:
            return AddonState.INCOMPATIBLE.value
        if addon_name in self.license_required_addons:
            return AddonState.LICENSE_REQUIRED.value
        return AddonState.NOT_INSTALLED.value

    def get_addon_error(self, addon_name: str) -> str | None:
        """Get the error message for an addon that failed to load."""
        return self._load_errors.get(addon_name)

    def reload_addon(self, addon_name: str) -> bool:
        """
        Reload an addon (disable then enable).

        Returns True if successful.
        """
        if addon_name not in self.loaded_addons:
            logger.warning(
                f"Cannot reload addon '{addon_name}': not currently loaded"
            )
            return False

        if self.is_job_active_callback and self.is_job_active_callback():
            logger.warning(
                f"Cannot reload addon '{addon_name}': jobs are active"
            )
            return False

        addon = self.loaded_addons.get(addon_name)
        if not addon:
            return False

        self._do_unload_addon(addon_name, addon)

        del self.disabled_addons[addon_name]
        if self.addon_config:
            self.addon_config.set_state(addon_name, ConfigAddonState.ENABLED)

        if self._check_version_compatibility(addon) != UpdateStatus.UP_TO_DATE:
            self.incompatible_addons[addon_name] = addon
            logger.info(f"Addon '{addon_name}' reloaded but is incompatible")
            return False

        self._import_and_register(addon, addon.metadata.provides.worker)
        self._import_and_register(addon, addon.metadata.provides.frontend)
        call_registration_hooks(self.plugin_mgr, registries=self.registries)
        if addon_name in self.loaded_addons:
            logger.info(f"Addon '{addon_name}' reloaded successfully")
            self.addon_state_changed.send(self, addon_name=addon_name)
            return True
        else:
            logger.error(f"Failed to reload addon '{addon_name}'")
            return False

    def _find_dependents(self, addon_name: str) -> list[str]:
        """
        Find all enabled addons that depend on the given addon.

        Returns:
            List of addon names that depend on this addon.
        """
        dependents = []
        for name, addon in self.loaded_addons.items():
            for req in addon.metadata.requires:
                req_name, _ = parse_requirement(req)
                if req_name == addon_name:
                    dependents.append(name)
                    break
        return dependents

    def can_disable(self, addon_name: str) -> tuple[bool, str]:
        """
        Check if an addon can be disabled.

        Returns:
            Tuple of (can_disable, reason). If can_disable is False,
            reason contains the explanation.
        """
        dependents = self._find_dependents(addon_name)
        if dependents:
            return False, f"Required by: {', '.join(dependents)}"
        return True, ""

    def get_missing_dependencies(
        self, addon_name: str
    ) -> list[tuple[str, str | None]]:
        """
        Get missing or disabled dependencies for an addon.

        Returns:
            List of (name, version_spec) tuples for missing dependencies.
        """
        addon = (
            self.loaded_addons.get(addon_name)
            or self.disabled_addons.get(addon_name)
            or self.incompatible_addons.get(addon_name)
        )
        if not addon:
            return []

        missing = []
        for req in addon.metadata.requires:
            req_name, version_spec = parse_requirement(req)
            if req_name not in self.loaded_addons:
                missing.append((req_name, version_spec))
        return missing

    def enable_addon_with_deps(
        self, addon_name: str
    ) -> tuple[bool, list[str]]:
        """
        Enable an addon along with its missing dependencies.

        Returns:
            Tuple of (success, list_of_enabled_addons).
        """
        addon = self.disabled_addons.get(addon_name)
        if not addon:
            logger.warning(f"Cannot enable addon: '{addon_name}' not found")
            return False, []

        missing = self.get_missing_dependencies(addon_name)
        enabled = []

        for req_name, _ in missing:
            if req_name in self.disabled_addons:
                if not self.enable_addon(req_name):
                    logger.error(
                        f"Failed to enable dependency '{req_name}' "
                        f"for '{addon_name}'"
                    )
                    for name in enabled:
                        self.disable_addon(name)
                    return False, []
                enabled.append(req_name)
            elif req_name not in self.loaded_addons:
                logger.error(
                    f"Missing dependency '{req_name}' for '{addon_name}' "
                    "is not installed"
                )
                for name in enabled:
                    self.disable_addon(name)
                return False, []

        if not self.enable_addon(addon_name):
            for name in enabled:
                self.disable_addon(name)
            return False, []

        enabled.append(addon_name)
        return True, enabled

    def get_license_required_addon(self, addon_name: str) -> Addon | None:
        """
        Get an addon that requires a license.

        Returns:
            The Addon object if found in license_required_addons, else None.
        """
        return self.license_required_addons.get(addon_name)

    def recheck_license(self, addon_name: str) -> tuple[bool, str]:
        """
        Recheck the license for an addon and attempt to load it if valid.

        Returns:
            Tuple of (success, message).
        """
        addon = self.license_required_addons.get(addon_name)
        if not addon:
            # A tiered addon is never blocked, but its tier can still
            # rise when a licence arrives, so tell it to re-read that.
            if self._tiered(addon_name):
                self.activate_addon(addon_name, ActivationReason.TIER_CHANGED)
                return True, "Tier updated"
            return False, "Addon not in license-required state"

        allowed, message, _ = self._check_license(addon)
        if not allowed:
            return False, message

        del self.license_required_addons[addon_name]

        self._import_and_register(addon, addon.metadata.provides.worker)
        self._import_and_register(addon, addon.metadata.provides.frontend)

        if addon_name in self.loaded_addons:
            call_registration_hooks(
                self.plugin_mgr, registries=self.registries
            )
            self.activate_addon(addon_name, ActivationReason.ENABLED)
            return True, "License validated, addon loaded successfully"

        return False, "Failed to load addon after license validation"

    def _tiered(self, addon_name: str) -> bool:
        """Whether an addon declares activation tiers."""
        addon = self.loaded_addons.get(addon_name) or self.disabled_addons.get(
            addon_name
        )
        if addon is None or not addon.metadata.license:
            return False
        return addon.metadata.license.has_tiers

    def get_all_license_required_addons(self) -> dict[str, Addon]:
        """
        Get all addons that require a license.

        Returns:
            Dict of addon_name -> Addon for all license-required addons.
        """
        return dict(self.license_required_addons)

    def get_all_addons(self) -> dict[str, Addon]:
        """
        Get all addons from all categories.

        Returns:
            Dict of addon_name -> Addon for all addons (loaded,
            license-required, disabled, and incompatible).
        """
        all_addons = {}
        for source in [
            self.loaded_addons,
            self.license_required_addons,
            self.disabled_addons,
            self.incompatible_addons,
        ]:
            all_addons.update(source)
        return all_addons
