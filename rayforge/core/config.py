import logging
import os
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from blinker import Signal

from ..machine.models.machine import Machine
from ..shared.util.atomic import atomic_write_yaml, load_yaml_with_backup
from . import config_schema
from .import_spec import RunOrder
from .vectorization_spec import LayerSource

logger = logging.getLogger(__name__)


class OpsColorMode(Enum):
    """Enum for ops color source options."""

    LASER = "laser"
    WORKFLOW = "workflow"


class StartupBehavior(Enum):
    """Enum for application startup behavior options."""

    NONE = "none"
    LAST_PROJECT = "last_project"
    SPECIFIC_PROJECT = "specific_project"


@dataclass
class CanvasViewState:
    """Persistent view toggle states for the 2D/3D canvases."""

    show_workpiece_image: bool = True
    show_workpieces: bool = True
    show_camera: bool = True
    show_travel_lines: bool = False
    show_nogo_zones: bool = True
    show_grid: bool = True
    show_models: bool = True
    show_tabs: bool = True
    perspective_mode: bool = False

    def to_dict(self) -> dict[str, bool]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CanvasViewState":
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


class Config:
    def __init__(self):
        self.machine: Machine | None = None
        self.theme: str = "system"
        # Default user preferences for units. Key is quantity, value is
        # unit name.
        self.unit_preferences: dict[str, str] = {
            "length": "mm",
            "speed": "mm/min",
            "acceleration": "mm/s²",
        }
        # Startup behavior: "none", "last_project", or "specific_project"
        self.startup_behavior: str = StartupBehavior.NONE.value
        # Path to the specific project to open on startup (when
        # startup_behavior is SPECIFIC_PROJECT)
        self.startup_project_path: Path | None = None
        # Track the last opened project path
        self.last_opened_project: Path | None = None
        # UI visibility states
        self.bottom_panel: dict[str, Any] | None = None
        self.right_panel_visible: bool = True
        self.sidebar_visible: bool = True
        self.sidebar_width: int = 300
        self.canvas_view: CanvasViewState = CanvasViewState()
        # Shop mode: large, high-contrast position readouts for
        # working at the machine. Off by default.
        self.shop_mode: bool = False
        self.auto_pipeline: bool = True
        self.ops_color_mode: OpsColorMode = OpsColorMode.WORKFLOW
        self.check_for_app_updates: bool = True
        # Whether to download new Windows packages in the background when
        # an update is available.
        self.auto_download_app_updates: bool = True
        self.check_for_addon_updates: bool = True
        self.external_addon_services_enabled: bool = True
        # Whether to watch imported files and offer to reload them when
        # they change on disk.
        self.watch_source_files: bool = True
        # Whether to prevent automatic system sleep while a job runs.
        self.prevent_sleep_while_working: bool = True
        # Usage tracking consent date: None = not asked, "" = declined,
        # ISO date string = consent given on that date
        self.usage_consent_date: str | None = None
        # Rayforge Cloud assistant consent date, set by the first-use
        # notice in the assistant dock.
        self.raycloud_assistant_consent_date: str | None = None
        # Default DPI for unitless SVG imports
        self.import_dpi: float = 96.0
        # Last-used layer source in the import dialog (a LayerSource
        # value). None until the user picks one; while None, the
        # dialog falls back to its file-based heuristics.
        self.import_layer_source: LayerSource | None = None
        # The order a new import's workflow runs in. A preference rather
        # than document state: auto-reload must never change a workflow
        # that already exists, so only a fresh import consults this.
        self.import_run_order: RunOrder = RunOrder.LAYER_BY_LAYER
        # Cache budget for the raygeo pipeline (default 2 GiB)
        self.cache_budget_bytes: int = 2 * 1024 * 1024 * 1024
        # Language preference: None = system default, or a code like "de"
        self.language: str | None = None
        # Default stock material UID: None = use the bundled fallback
        # material (oak). When the user picks a material in the
        # settings, its UID is stored here.
        self.default_stock_material_uid: str | None = None
        # Default stock thickness in mm, applied to new stock assets.
        self.default_stock_thickness_mm: float = 18.0
        # Whether the first-run machine setup wizard has been completed
        # (or dismissed). Absent in older configs; the wizard itself
        # only triggers while placeholder machines are the only ones.
        self.setup_completed: bool = False
        # Mouse gesture bindings: maps context_id -> (slot_id ->
        # binding spec string). A value of None marks the slot as
        # unassigned. Absent entries fall back to the slot defaults
        # declared in the gesture registry.
        self.gesture_bindings: dict[str, dict[str, str | None]] = {}
        self.changed = Signal()

    def set_machine(self, machine: Machine | None):
        if self.machine == machine:
            return
        if self.machine:
            self.machine.changed.disconnect(self.changed.send)
        self.machine = machine
        self.changed.send(self)
        if self.machine:
            self.machine.changed.connect(self.changed.send)

    def set_theme(self, theme: str):
        """Sets the application theme preference."""
        if self.theme == theme:
            return
        self.theme = theme
        self.changed.send(self)

    def set_unit_preference(self, quantity: str, unit_name: str):
        """Sets the user's preferred display unit for a quantity."""
        if self.unit_preferences.get(quantity) == unit_name:
            return
        self.unit_preferences[quantity] = unit_name
        self.changed.send(self)

    def set_startup_behavior(self, behavior: StartupBehavior):
        """Sets the startup behavior preference."""
        behavior_value = behavior.value
        if self.startup_behavior == behavior_value:
            return
        self.startup_behavior = behavior_value
        self.changed.send(self)

    def set_startup_project_path(self, path: Path | None):
        """Sets the specific project path to open on startup."""
        if self.startup_project_path == path:
            return
        self.startup_project_path = path
        self.changed.send(self)

    def set_last_opened_project(self, path: Path | None):
        """Sets the last opened project path."""
        if self.last_opened_project == path:
            return
        self.last_opened_project = path
        self.changed.send(self)

    def set_bottom_panel(self, data: dict[str, Any] | None):
        if self.bottom_panel == data:
            return
        self.bottom_panel = data
        self.changed.send(self)

    def set_right_panel_visible(self, visible: bool):
        """Sets the right panel visibility state."""
        if self.right_panel_visible == visible:
            return
        self.right_panel_visible = visible
        self.changed.send(self)

    def set_sidebar_visible(self, visible: bool):
        """Sets the sidebar visibility state."""
        if self.sidebar_visible == visible:
            return
        self.sidebar_visible = visible
        self.changed.send(self)

    def set_sidebar_width(self, width: int):
        """Sets the sidebar width in pixels."""
        width = max(0, int(width))
        if self.sidebar_width == width:
            return
        self.sidebar_width = width
        self.changed.send(self)

    def set_shop_mode(self, enabled: bool):
        """Sets whether shop mode enlarges the position readouts."""
        if self.shop_mode == enabled:
            return
        self.shop_mode = enabled
        self.changed.send(self)

    def set_import_dpi(self, dpi: float):
        """Sets the default DPI for unitless SVG imports."""
        if self.import_dpi == dpi:
            return
        self.import_dpi = dpi
        self.changed.send(self)

    def set_import_layer_source(self, source: LayerSource):
        """Remembers the last-used layer source for vector imports."""
        if self.import_layer_source == source:
            return
        self.import_layer_source = source
        self.changed.send(self)

    def set_import_run_order(self, order: RunOrder):
        """Remembers the last-used run order for a new import."""
        if self.import_run_order == order:
            return
        self.import_run_order = order
        self.changed.send(self)

    def set_cache_budget_bytes(self, budget: int):
        """Sets the pipeline cache budget in bytes."""
        if self.cache_budget_bytes == budget:
            return
        self.cache_budget_bytes = budget
        self.changed.send(self)

    def set_auto_pipeline(self, enabled: bool):
        """Sets whether the pipeline recalculates automatically."""
        if self.auto_pipeline == enabled:
            return
        self.auto_pipeline = enabled
        self.changed.send(self)

    def set_check_for_app_updates(self, enabled: bool):
        """Sets whether to check for application updates on startup."""
        if self.check_for_app_updates == enabled:
            return
        self.check_for_app_updates = enabled
        self.changed.send(self)

    def set_auto_download_app_updates(self, enabled: bool):
        """Sets whether new packages are downloaded in the background."""
        if self.auto_download_app_updates == enabled:
            return
        self.auto_download_app_updates = enabled
        self.changed.send(self)

    def set_check_for_addon_updates(self, enabled: bool):
        """Sets whether to check for addon updates on startup."""
        if self.check_for_addon_updates == enabled:
            return
        self.check_for_addon_updates = enabled
        self.changed.send(self)

    def set_external_addon_services_enabled(self, enabled: bool):
        """Sets whether external addon services may be used."""
        if self.external_addon_services_enabled == enabled:
            return
        self.external_addon_services_enabled = enabled
        self.changed.send(self)

    def set_watch_source_files(self, enabled: bool):
        """Sets whether imported files are watched for changes."""
        if self.watch_source_files == enabled:
            return
        self.watch_source_files = enabled
        self.changed.send(self)

    def set_prevent_sleep_while_working(self, enabled: bool):
        """Sets whether automatic system sleep is blocked during jobs."""
        if self.prevent_sleep_while_working == enabled:
            return
        self.prevent_sleep_while_working = enabled
        self.changed.send(self)

    def set_ops_color_mode(self, mode: OpsColorMode):
        """Sets the ops color mode."""
        if self.ops_color_mode == mode:
            return
        self.ops_color_mode = mode
        self.changed.send(self)

    def set_language(self, language: str | None):
        """Sets the UI language preference.

        Args:
            language: Language code (e.g. "de") or None for system default.
        """
        if self.language == language:
            return
        self.language = language
        self.changed.send(self)

    def set_default_stock_material(self, uid: str | None):
        """Sets the default stock material UID.

        Args:
            uid: Material UID, or None to use the bundled fallback.
        """
        if self.default_stock_material_uid == uid:
            return
        self.default_stock_material_uid = uid
        self.changed.send(self)

    def set_default_stock_thickness(self, thickness_mm: float):
        """Sets the default stock thickness in mm."""
        if self.default_stock_thickness_mm == thickness_mm:
            return
        self.default_stock_thickness_mm = thickness_mm
        self.changed.send(self)

    def set_setup_completed(self, completed: bool):
        """Marks the first-run machine setup wizard as handled."""
        if self.setup_completed == completed:
            return
        self.setup_completed = completed
        self.changed.send(self)

    def set_usage_consent(self, consent: bool):
        """Sets the usage tracking consent preference."""
        new_value = ""
        if consent:
            new_value = datetime.now(tz=UTC).isoformat()
        if self.usage_consent_date == new_value:
            return
        self.usage_consent_date = new_value
        self.changed.send(self)

    def set_raycloud_assistant_consent(self):
        """Records that the Rayforge Cloud assistant notice was accepted."""
        self.raycloud_assistant_consent_date = datetime.now(tz=UTC).isoformat()
        self.changed.send(self)

    @property
    def has_consented_raycloud_assistant(self) -> bool:
        """Whether the first-use notice for the assistant was accepted."""
        return bool(self.raycloud_assistant_consent_date)

    def set_gesture_binding(
        self, context_id: str, slot_id: str, value: str | None
    ):
        """
        Stores a custom gesture binding for a slot.

        Args:
            context_id: The gesture context the slot belongs to.
            slot_id: The gesture slot to bind.
            value: The serialized gesture spec, or None to mark the
                slot as unassigned.
        """
        per_context = self.gesture_bindings.setdefault(context_id, {})
        if slot_id in per_context and per_context[slot_id] == value:
            return
        per_context[slot_id] = value
        self.changed.send(self)

    def reset_gesture_binding(self, context_id: str, slot_id: str):
        """Removes a custom gesture binding, restoring the default."""
        per_context = self.gesture_bindings.get(context_id)
        if not per_context or slot_id not in per_context:
            return
        del per_context[slot_id]
        if not per_context:
            del self.gesture_bindings[context_id]
        self.changed.send(self)

    @property
    def has_consented_tracking(self) -> bool:
        """Returns True if user has consented to usage tracking after
        the current policy date."""
        if not self.usage_consent_date or self.usage_consent_date == "":
            return False
        try:
            consent_date = datetime.fromisoformat(self.usage_consent_date)
            policy_date = datetime(2026, 2, 24, tzinfo=UTC)
            return consent_date >= policy_date
        except (ValueError, TypeError):
            return False

    @property
    def has_declined_tracking(self) -> bool:
        """Returns True if user has explicitly declined usage tracking."""
        return self.usage_consent_date == ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": config_schema.CURRENT_CONFIG_SCHEMA_VERSION,
            "machine": self.machine.id if self.machine else None,
            "theme": self.theme,
            "unit_preferences": self.unit_preferences,
            "startup_behavior": self.startup_behavior,
            "startup_project_path": (
                str(self.startup_project_path)
                if self.startup_project_path
                else None
            ),
            "last_opened_project": (
                str(self.last_opened_project)
                if self.last_opened_project
                else None
            ),
            "bottom_panel": self.bottom_panel,
            "right_panel_visible": self.right_panel_visible,
            "sidebar_visible": self.sidebar_visible,
            "sidebar_width": self.sidebar_width,
            "canvas_view": self.canvas_view.to_dict(),
            "shop_mode": self.shop_mode,
            "auto_pipeline": self.auto_pipeline,
            "check_for_app_updates": self.check_for_app_updates,
            "auto_download_app_updates": self.auto_download_app_updates,
            "check_for_addon_updates": self.check_for_addon_updates,
            "external_addon_services_enabled": (
                self.external_addon_services_enabled
            ),
            "watch_source_files": self.watch_source_files,
            "prevent_sleep_while_working": self.prevent_sleep_while_working,
            "ops_color_mode": self.ops_color_mode.value,
            "usage_consent_date": self.usage_consent_date,
            "raycloud_assistant_consent_date": (
                self.raycloud_assistant_consent_date
            ),
            "import_dpi": self.import_dpi,
            "import_layer_source": (
                self.import_layer_source.value
                if self.import_layer_source
                else None
            ),
            "import_run_order": self.import_run_order.value,
            "cache_budget_bytes": self.cache_budget_bytes,
            "language": self.language,
            "default_stock_material_uid": self.default_stock_material_uid,
            "default_stock_thickness_mm": self.default_stock_thickness_mm,
            "setup_completed": self.setup_completed,
            "gesture_bindings": self.gesture_bindings,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], get_machine_by_id) -> "Config":
        data = config_schema.migrate(data)
        config = cls()
        config.theme = data.get("theme", "system")

        # Load unit preferences, falling back to defaults for safety
        default_prefs = {
            "length": "mm",
            "speed": "mm/min",
            "acceleration": "mm/s²",
        }
        loaded_prefs = data.get("unit_preferences", default_prefs)
        # Ensure all default keys are present
        default_prefs.update(loaded_prefs)
        config.unit_preferences = default_prefs

        # Load startup behavior
        default_behavior = StartupBehavior.NONE.value
        startup_behavior = data.get("startup_behavior", default_behavior)
        try:
            StartupBehavior(startup_behavior)
            config.startup_behavior = startup_behavior
        except ValueError:
            logger.warning(
                f"Invalid startup behavior in config: {startup_behavior}. "
                f"Using default: {default_behavior}"
            )
            config.startup_behavior = default_behavior

        # Load startup project path
        startup_project_path_str = data.get("startup_project_path")
        if startup_project_path_str:
            config.startup_project_path = Path(startup_project_path_str)

        # Load last opened project path
        last_opened_project_str = data.get("last_opened_project")
        if last_opened_project_str:
            config.last_opened_project = Path(last_opened_project_str)

        # Load UI visibility states
        config.bottom_panel = data.get("bottom_panel", None)
        config.right_panel_visible = data.get("right_panel_visible", True)
        config.sidebar_visible = data.get("sidebar_visible", True)
        config.sidebar_width = data.get("sidebar_width", 300)
        config.canvas_view = CanvasViewState.from_dict(
            data.get("canvas_view", {})
        )
        config.shop_mode = data.get("shop_mode", False)
        config.auto_pipeline = data.get("auto_pipeline", True)
        config.check_for_app_updates = data.get("check_for_app_updates", True)
        config.auto_download_app_updates = data.get(
            "auto_download_app_updates", True
        )
        config.check_for_addon_updates = data.get(
            "check_for_addon_updates", True
        )
        config.external_addon_services_enabled = data.get(
            "external_addon_services_enabled", True
        )
        config.watch_source_files = data.get("watch_source_files", True)
        config.prevent_sleep_while_working = data.get(
            "prevent_sleep_while_working", True
        )

        ops_color_mode_str = data.get(
            "ops_color_mode", OpsColorMode.WORKFLOW.value
        )
        try:
            config.ops_color_mode = OpsColorMode(ops_color_mode_str)
        except ValueError:
            config.ops_color_mode = OpsColorMode.WORKFLOW

        # Load usage tracking consent date
        config.usage_consent_date = data.get("usage_consent_date", None)
        config.raycloud_assistant_consent_date = data.get(
            "raycloud_assistant_consent_date", None
        )

        # Load import DPI
        config.import_dpi = data.get("import_dpi", 96.0)

        # Load remembered import layer source (None = not chosen yet)
        layer_source_str = data.get("import_layer_source")
        if layer_source_str:
            try:
                config.import_layer_source = LayerSource(layer_source_str)
            except ValueError:
                logger.warning(
                    f"Invalid import layer source in config: "
                    f"{layer_source_str}. Ignoring."
                )

        # Load the remembered run order for new imports
        run_order_str = data.get("import_run_order")
        if run_order_str:
            try:
                config.import_run_order = RunOrder(run_order_str)
            except ValueError:
                logger.warning(
                    f"Invalid import run order in config: "
                    f"{run_order_str}. Ignoring."
                )

        # Load cache budget
        config.cache_budget_bytes = data.get(
            "cache_budget_bytes", 2 * 1024 * 1024 * 1024
        )

        # Load language preference (None = system default)
        config.language = data.get("language", None)

        # Load default stock material (None = bundled fallback)
        config.default_stock_material_uid = data.get(
            "default_stock_material_uid", None
        )

        # Load default stock thickness
        config.default_stock_thickness_mm = data.get(
            "default_stock_thickness_mm", 18.0
        )

        # Load first-run setup flag
        config.setup_completed = data.get("setup_completed", False)

        # Load custom mouse gesture bindings
        config.gesture_bindings = cls._load_gesture_bindings(
            data.get("gesture_bindings", {})
        )

        # Get the machine by ID. add fallbacks in case the machines
        # no longer exist.
        machine_id = data.get("machine")
        machine = None
        if machine_id is not None:
            machine = get_machine_by_id(machine_id)
            if machine is None:
                msg = f"config references unknown machine {machine_id}"
                logger.error(msg)
        if machine:
            config.set_machine(machine)

        return config

    @staticmethod
    def _load_gesture_bindings(data: Any) -> dict[str, dict[str, str | None]]:
        """
        Validates the stored gesture bindings, dropping malformed
        entries. Binding specs are validated against the gesture
        registry at lookup time, because unknown contexts and slots
        are legal in the config (e.g. written by an addon that is
        currently disabled).
        """
        if not isinstance(data, dict):
            logger.warning("Invalid gesture bindings in config, ignoring.")
            return {}
        bindings: dict[str, dict[str, str | None]] = {}
        for context_id, per_context in data.items():
            if not isinstance(per_context, dict):
                logger.warning(
                    f"Invalid gesture bindings for '{context_id}', ignoring."
                )
                continue
            valid: dict[str, str | None] = {}
            for slot_id, value in per_context.items():
                if value is None or isinstance(value, str):
                    valid[str(slot_id)] = value
                else:
                    logger.warning(
                        f"Invalid gesture binding '{slot_id}' for "
                        f"'{context_id}', ignoring."
                    )
            if valid:
                bindings[str(context_id)] = valid
        return bindings


class ConfigManager:
    def __init__(self, filepath: Path, machine_mgr):
        self.filepath = filepath
        self.machine_mgr = machine_mgr
        self.config: Config = Config()

        # Load first, which may trigger 'changed' signals if defaults are set
        self.load()
        # Connect the auto-save handler *after* loading is complete.
        self.config.changed.connect(self._on_config_changed)
        # Listen to machine removal to update config if needed
        self.machine_mgr.machine_removed.connect(self._on_machine_removed)

    def _on_config_changed(self, sender, **kwargs):
        self.save()

    def _on_machine_removed(self, sender, machine_id):
        """Handle machine removal by clearing config reference if needed."""
        if self.config.machine and self.config.machine.id == machine_id:
            msg = f"Current machine {machine_id} removed, clearing config"
            logger.info(msg)
            # Clear the machine reference
            self.config.set_machine(None)
            # If there are other machines available, select the first one
            if self.machine_mgr.machines:
                # Sort by ID for deterministic selection
                first_machine = min(
                    self.machine_mgr.machines.values(), key=lambda m: m.id
                )
                self.config.set_machine(first_machine)
                logger.info(f"Selected new machine {first_machine.id}")

    def save(self):
        if not self.config:
            return
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_yaml(self.filepath, self.config.to_dict())

    def load(self) -> "Config":
        if not self.filepath.exists():
            logger.info("Config file does not exist, creating default config.")
            self.config = Config()
            return self.config

        try:
            data, recovered = load_yaml_with_backup(self.filepath)
            if not data:
                logger.info("Config file is empty, creating default config.")
                self.config = Config()
            else:
                if recovered:
                    self._repair_corrupted()
                machine_id = data.get("machine")
                logger.info(f"Loading config with machine_id: {machine_id}")
                self.config = Config.from_dict(
                    data, self.machine_mgr.get_machine_by_id
                )
                if self.config.machine:
                    logger.info(
                        f"Config loaded with machine: "
                        f"{self.config.machine.id} "
                        f"({self.config.machine.name})"
                    )
                else:
                    logger.info("Config loaded but no machine set.")
        except (OSError, yaml.YAMLError) as e:
            logger.error(
                f"Failed to load config file: {e}. Creating a default config."
            )
            self.config = Config()

        return self.config

    def _repair_corrupted(self) -> None:
        """Moves a primary file that failed to parse out of the way.

        Called only after a successful backup recovery so the damaged
        file no longer shadows the good backup on future starts. The
        recovered settings are written back on the next save.
        """
        corrupt_path = self.filepath.with_name(self.filepath.name + ".corrupt")
        try:
            os.replace(self.filepath, corrupt_path)
            logger.warning(
                "Moved unreadable %s to %s; the recovered settings "
                "will be written back on the next save.",
                self.filepath,
                corrupt_path,
            )
        except OSError as e:
            logger.warning("Could not quarantine %s: %s", self.filepath, e)
