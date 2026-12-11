"""Registry for addon-contributed bottom-panel items.

An item supplies a factory rather than a live widget, so the registry can
be populated before the main window's bottom panel exists. The panel
instantiates the widget when it builds the dock and removes it when the
addon is disabled.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from blinker import Signal

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BottomPanelItem:
    """One item an addon contributes to the bottom panel."""

    name: str
    label: str
    icon_name: str
    factory: Callable[[], object]
    expands: bool = True
    #: Name of another item whose dock area should host this item by
    #: default. Empty means the assets area.
    buddy: str = ""


class BottomPanelRegistry:
    """Collects bottom-panel items contributed by addons."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[BottomPanelItem, str]] = {}
        self.changed = Signal()

    def register(self, item: BottomPanelItem, addon_name: str = "") -> None:
        """Adds one item, keyed by its stable name."""
        if item.name in self._items:
            logger.warning(
                "Bottom panel item %r is already registered", item.name
            )
            return
        self._items[item.name] = (item, addon_name)
        logger.debug(
            "Registered bottom panel item %r for %r",
            item.name,
            addon_name,
        )
        self.changed.send(self)

    def get_items(self) -> list[BottomPanelItem]:
        """Returns the registered items in insertion order."""
        return [item for item, _addon in self._items.values()]

    def get_registered_items(self) -> list[tuple[BottomPanelItem, str]]:
        """Returns items paired with their contributing addon."""
        return list(self._items.values())

    def unregister_all_from_addon(self, addon_name: str) -> int:
        """Removes every item contributed by the named addon."""
        names = [
            name
            for name, (_item, owner) in self._items.items()
            if owner == addon_name
        ]
        for name in names:
            del self._items[name]
        if names:
            logger.info(
                "Removed %d bottom panel item(s) from %r",
                len(names),
                addon_name,
            )
            self.changed.send(self)
        return len(names)


bottom_panel_registry = BottomPanelRegistry()
