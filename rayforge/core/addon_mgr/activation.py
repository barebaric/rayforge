"""Per-addon activation callbacks.

An addon that needs to configure itself before it is useful — ask for
an API key, choose preferences, show a first-run page — registers a
callback here and Rayforge calls it at the moment the addon becomes
active.

It lives beside the addon manager because it is part of the addon
lifecycle, the same as loading, enabling and unloading: the manager
owns the state activation is driven from, so the dispatch and the
state cannot drift apart.

Why a registry and not a hookspec: pluggy's ``PluginManager.hook``
broadcasts to every registered plugin, so a plain hook cannot address
one addon — the reason the old ``on_unload`` hook tore down every
addon whenever one was disabled, and the reason it became the unload
registry. Activation is inherently per-addon too, so it is dispatched
by name instead, and this class implements the same
``unregister_all_from_addon`` protocol as the other registries so an
unloaded addon's callbacks disappear with it.

Lifecycle hooks keep their own jobs: ``rayforge_init`` is "the context
exists", ``main_window_ready`` is "the window exists", and activation is
"this addon just started being in effect". The first two fire once at
startup; activation fires on enable as well, which is what makes an
addon enabled from the Addon Manager able to set itself up.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto

from blinker import Signal

logger = logging.getLogger(__name__)


class ActivationReason(Enum):
    """Why an addon is being activated."""

    #: The application finished starting; the addon was already enabled.
    STARTUP = auto()
    #: The user just enabled the addon in the Addon Manager.
    ENABLED = auto()
    #: A licence or tier change made the addon active.
    TIER_CHANGED = auto()


@dataclass(frozen=True)
class ActivationContext:
    """What an activation callback is told."""

    addon_name: str
    reason: ActivationReason
    #: The addon's active tier, empty when it has none. A callback uses
    #: this to decide whether to upsell; it is never a security boundary,
    #: because it comes from a local manifest.
    tier: str = ""


ActivationCallback = Callable[[ActivationContext], None]


class ActivationRegistry:
    """
    Holds one activation callback per addon.

    The callback is expected to be quick and to present its own UI; it
    runs on the main thread at a point where the window is already up
    for ``ENABLED`` and ``TIER_CHANGED``.
    """

    def __init__(self) -> None:
        self._callbacks: dict[str, ActivationCallback] = {}
        #: Fires with the addon name after a successful activation, so
        #: the Addon Manager can refresh any state it displays.
        self.activated = Signal()

    def register(self, addon_name: str, callback: ActivationCallback) -> None:
        """Register an addon's activation callback.

        Re-registering the same addon replaces the callback, which is
        what a reload needs.
        """
        if not addon_name:
            logger.warning("Ignoring activation without an addon name")
            return
        self._callbacks[addon_name] = callback
        logger.debug("Registered activation callback for %r", addon_name)

    def unregister_all_from_addon(self, addon_name: str) -> int:
        """Drops an addon's callback. Returns how many were removed."""
        if self._callbacks.pop(addon_name, None) is None:
            return 0
        return 1

    def has(self, addon_name: str) -> bool:
        """Whether the addon asked to be activated."""
        return addon_name in self._callbacks

    def run(
        self,
        addon_name: str,
        reason: ActivationReason,
        tier: str = "",
    ) -> bool:
        """Activates one addon. Returns whether it had a callback.

        A failing callback must not stop the addon from being usable:
        the addon has already been imported and its registrations are
        in place, so the failure is logged and the application keeps
        running rather than forcing the user to restart.
        """
        callback = self._callbacks.get(addon_name)
        if callback is None:
            return False

        context = ActivationContext(
            addon_name=addon_name, reason=reason, tier=tier
        )
        try:
            callback(context)
        except Exception:
            logger.exception(
                "Activation callback for %r failed (%s)",
                addon_name,
                reason.name.lower(),
            )
            return True

        self.activated.send(self, addon_name=addon_name)
        return True

    def addon_names(self) -> list[str]:
        """The addons that registered a callback, in registration order."""
        return list(self._callbacks)


#: The single registry the application and addons share.
activation_registry = ActivationRegistry()
