"""Per-addon unload callbacks.

An addon that opened a window, spawned a helper or subscribed to a
signal registers a callback here, and Rayforge calls it when the addon
is disabled or unloaded.

Why a registry and not a hook: ``on_unload`` was a plain pluggy hook,
and pluggy broadcasts — disabling one addon ran every addon's teardown.
Teardown is inherently per-addon, so it is dispatched by name, the same
way activation is, and the class implements the same
``unregister_all_from_addon`` protocol as the other registries so an
unloaded addon's callback disappears with it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

logger = logging.getLogger(__name__)


UnloadCallback = Callable[[], None]


class UnloadRegistry:
    """Holds one unload callback per addon."""

    def __init__(self) -> None:
        self._callbacks: dict[str, UnloadCallback] = {}

    def register(self, addon_name: str, callback: UnloadCallback) -> None:
        """Registers an addon's unload callback.

        Re-registering the same addon replaces the callback, which is
        what a reload needs.
        """
        if not addon_name:
            logger.warning("Ignoring unload callback without an addon name")
            return
        self._callbacks[addon_name] = callback
        logger.debug("Registered unload callback for %r", addon_name)

    def unregister_all_from_addon(self, addon_name: str) -> int:
        """Drops an addon's callback. Returns how many were removed."""
        if self._callbacks.pop(addon_name, None) is None:
            return 0
        return 1

    def has(self, addon_name: str) -> bool:
        """Whether the addon registered a callback."""
        return addon_name in self._callbacks

    def run(self, addon_name: str) -> bool:
        """Runs one addon's callback. Returns whether it had one.

        A failing callback must not stop the unload: the resources it
        was meant to release are going away either way, so the failure
        is logged and the unload continues.
        """
        callback = self._callbacks.get(addon_name)
        if callback is None:
            return False

        try:
            callback()
        except Exception:
            logger.exception("Unload callback for %r failed", addon_name)
        finally:
            # A failed teardown is not retried: the addon is going away
            # either way, and a reload registers a fresh callback.
            self._callbacks.pop(addon_name, None)
        return True

    def addon_names(self) -> list[str]:
        """The addons that registered a callback, in registration order."""
        return list(self._callbacks)


#: The single registry the application and addons share.
unload_registry = UnloadRegistry()
