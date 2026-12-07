"""The registry table: which registries exist and which hook fills them.

A registry module registers itself here when it is imported, so this
module knows nothing about any concrete registry. That matters for two
reasons.

Layering: a table that named modules directly would make the lower
layers point upwards. ``rayforge.addon_mgr.activation`` in particular
imports ``addon_manager``, which imports this module, so naming it here
would close a cycle the moment the string was followed.

Extensibility: a new registry adds one call in its own module instead of
an edit here, so nobody has to remember to update a central list, and
two people adding registries do not conflict.

Who imports the registry modules is a separate question, answered by
``rayforge.registries``: importing them is what triggers registration.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RegistryEntry:
    """One registry, and the hook an addon uses to fill it.

    Attributes:
        hook_name: The pluggy hook that populates this registry, or
            None for a registry addons fill as a side effect of another
            hook. Those still belong here, so that unloading an addon
            can clean them.
        param_name: The keyword the hook is called with.
        registry: The registry instance itself. Held directly rather
            than as a module path, because the module registering itself
            already has its instance.
        worker_ok: Whether the registry is usable in worker processes,
            where no GUI exists.
        needs_window: Whether the hook needs the main window. These are
            called only once the window exists, which is later than the
            other hooks and again when an addon is enabled at runtime.
    """

    hook_name: str | None
    param_name: str
    registry: Any
    worker_ok: bool
    needs_window: bool


_ENTRIES: list[RegistryEntry] = []


def register_registry(entry: RegistryEntry) -> None:
    """Adds a registry to the table.

    Called at import time by each registry module. Registering the same
    ``param_name`` twice replaces the earlier entry: a reloaded module
    is still one registry, and the newest instance is the live one.
    """
    for index, existing in enumerate(_ENTRIES):
        if existing.param_name == entry.param_name:
            _ENTRIES[index] = entry
            logger.debug("Replaced registry %r", entry.param_name)
            return
    _ENTRIES.append(entry)


def get_registry_entries() -> list[RegistryEntry]:
    """The registered entries, in the order the modules were imported."""
    return list(_ENTRIES)


#: Managers that are not registries but are filled by a hook all the
#: same. They are resolved lazily because building one is expensive and
#: most sessions never touch it.
LAZY_MANAGERS = {
    "library_manager": (
        "register_material_libraries",
        "library_manager",
    ),
    "model_manager": (
        "register_model_libraries",
        "model_manager",
    ),
}


def get_registries(headless: bool = False) -> dict[str, Any]:
    """Every usable registry, keyed by the hook's parameter name."""
    return {
        entry.param_name: entry.registry
        for entry in _ENTRIES
        if not (headless and not entry.worker_ok)
    }


def call_registration_hooks(
    plugin_mgr,
    headless: bool = False,
    registries: dict[str, Any] | None = None,
    window_required: bool = False,
):
    """Calls the registration hooks for the registered entries.

    This is the single entry point for registration hook invocation,
    used during app startup, addon enable/reload, and worker init.

    Args:
        plugin_mgr: The pluggy PluginManager instance.
        headless: If True, skip registries that need a GUI.
        registries: Optional pre-resolved registries. Anything missing
            here falls back to the registered instance.
        window_required: If True, call only the hooks that need the main
            window (e.g. during addon enable/reload at runtime). If
            False, call the rest (startup and worker init).
    """
    resolved = registries or {}
    for entry in _ENTRIES:
        if entry.hook_name is None:
            continue
        if window_required != entry.needs_window:
            continue
        if headless and not entry.worker_ok:
            continue
        registry = resolved.get(entry.param_name, entry.registry)
        getattr(plugin_mgr.hook, entry.hook_name)(
            **{entry.param_name: registry}
        )

    if not window_required:
        for key, (hook_name, param_name) in LAZY_MANAGERS.items():
            registry = resolved.get(key)
            if registry is not None:
                logger.debug(f"Calling {hook_name} hook")
                getattr(plugin_mgr.hook, hook_name)(**{param_name: registry})
