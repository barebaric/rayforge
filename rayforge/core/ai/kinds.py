"""Provider kinds: what kinds of AI provider Rayforge knows about.

A kind is a named factory plus the fields and capabilities that go with
it. The built-in one is OpenAI-compatible chat; an addon can register a
kind of its own through the ``register_ai_provider_kinds`` hook, which
is what lets a service the app did not anticipate appear in the same
settings list as the rest.

Why a registry and not an enum: the enum this replaces had one member
and was hardcoded in six places, so adding a kind meant editing core for
one addon's benefit. A registry turns that into one call in the addon's
own module, and the settings page renders whatever the kind declares.

The registry implements ``unregister_all_from_addon`` like every other
registry, so disabling an addon removes its kind and nothing else. A
provider configured for a kind that is no longer registered is skipped
with a log rather than failing the whole load: a user who disables an
addon should keep their chat provider working.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from blinker import Signal

from ..registration import RegistryEntry, register_registry
from .provider import AICapability

if TYPE_CHECKING:
    from .provider import AIProvider, AIProviderConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FieldSpec:
    """One configuration field a provider kind needs.

    Rendered as a row in the provider editor and stored in
    ``AIProviderConfig.options`` under ``key``. Only the fields a kind
    actually needs appear, so a depth provider can ask for a resolution
    without every chat provider growing a blank row for it.

    Attributes:
        key: Storage key in ``options``. Must be stable — it ends up in
            the user's ``ai.yaml``.
        label: Human-readable row title.
        kind: ``"text"``, ``"password"``, ``"int"`` or ``"float"``.
        default: Value used when the option is absent.
        subtitle: Optional help text under the row.
        minimum: Lower bound for the numeric kinds.
        maximum: Upper bound for the numeric kinds.
    """

    key: str
    label: str
    kind: str = "text"
    default: Any = ""
    subtitle: str = ""
    minimum: float | None = None
    maximum: float | None = None


@dataclass(frozen=True)
class AIProviderKind:
    """A kind of AI provider.

    Attributes:
        id: Stable identifier stored in ``ai.yaml``. Never translate it
            and never change it; an existing configuration refers to it.
        label: Human-readable name for the type dropdown.
        factory: Builds a provider instance from a configuration.
        capabilities: What providers of this kind can do.
        extra_fields: Configuration fields beyond the common ones.
        addon_name: The addon that registered it, for cleanup.
    """

    id: str
    label: str
    factory: Callable[[AIProviderConfig], AIProvider]
    capabilities: frozenset[AICapability] = frozenset({AICapability.CHAT})
    extra_fields: tuple[FieldSpec, ...] = ()
    addon_name: str = ""


class AIProviderKindRegistry:
    """The registered provider kinds, keyed by id."""

    def __init__(self) -> None:
        self._kinds: dict[str, AIProviderKind] = {}
        #: Fires when a kind is added or removed, so an open settings
        #: page can rebuild its type dropdown.
        self.changed = Signal()

    def register(self, kind: AIProviderKind) -> None:
        """Registers a kind, replacing an earlier one with the same id."""
        if not kind.id:
            logger.warning("Ignoring an AI provider kind without an id")
            return
        self._kinds[kind.id] = kind
        logger.debug("Registered AI provider kind %r", kind.id)
        self.changed.send(self)

    def unregister_all_from_addon(self, addon_name: str) -> int:
        """Drops every kind an addon registered. Returns the count."""
        doomed = [
            kind_id
            for kind_id, kind in self._kinds.items()
            if kind.addon_name == addon_name
        ]
        for kind_id in doomed:
            del self._kinds[kind_id]
        if doomed:
            logger.info(
                "Removed %d AI provider kinds from %r",
                len(doomed),
                addon_name,
            )
            self.changed.send(self)
        return len(doomed)

    def get(self, kind_id: str) -> AIProviderKind | None:
        """The kind with this id, or None when it is not registered."""
        return self._kinds.get(kind_id)

    def all(self) -> list[AIProviderKind]:
        """Every registered kind, in registration order."""
        return list(self._kinds.values())

    def ids(self) -> list[str]:
        """The registered ids, in registration order."""
        return list(self._kinds)


#: The single registry the application and addons share.
ai_provider_kind_registry = AIProviderKindRegistry()

register_registry(
    RegistryEntry(
        "register_ai_provider_kinds",
        "ai_provider_kind_registry",
        ai_provider_kind_registry,
        worker_ok=True,
        # Registering only stores a factory and a field list, which
        # touch no widgets, so this runs with the startup hooks.
        needs_window=False,
    )
)
