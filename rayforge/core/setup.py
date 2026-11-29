"""
Defines the Setup class: one machine configuration within a document.
"""

from __future__ import annotations

import logging
import math
from gettext import gettext as _
from typing import TYPE_CHECKING, Any

from ..context import get_context
from .item import DocItem

if TYPE_CHECKING:
    from .material import Material
    from .stock import StockItem
    from .workflow import Workflow
    from .workpiece import WorkPiece

logger = logging.getLogger(__name__)


class Setup(DocItem):
    """
    One machine configuration: WCS, rotary attachment, and stock.

    A Setup owns no document content. Workflows reference a setup by
    uid for their machine settings, and the setup references stock
    items by uid. Parts are document-global and never belong to a
    setup.
    """

    def __init__(self, name: str):
        """Initializes a Setup instance.

        Args:
            name: The user-facing name of the setup.
        """
        super().__init__(name=name)
        self.rotary_enabled: bool = False
        self.rotary_diameter: float = 25.0
        self.rotary_module_uid: str | None = None
        self.stock_material_uid: str | None = None
        self.wcs: str | None = None
        # Stock items this setup can process, by uid. The document
        # owns the items themselves.
        self.stock_uids: list[str] = []

        # Forward compatibility: store unknown attributes
        self.extra: dict[str, Any] = {}

    def to_dict(self) -> dict:
        """Serializes the setup to a dictionary."""
        result = {
            "uid": self.uid,
            "type": "setup",
            "name": self.name,
            "rotary_enabled": self.rotary_enabled,
            "rotary_diameter": self.rotary_diameter,
            "rotary_module_uid": self.rotary_module_uid,
            "stock_material_uid": self.stock_material_uid,
            "wcs": self.wcs,
            "stock_uids": list(self.stock_uids),
        }
        result.update(self.extra)
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Setup:
        """Deserializes a dictionary into a Setup instance."""
        known_keys = {
            "uid",
            "type",
            "name",
            "rotary_enabled",
            "rotary_diameter",
            "rotary_module_uid",
            "stock_material_uid",
            "wcs",
            "stock_uids",
        }
        extra = {k: v for k, v in data.items() if k not in known_keys}

        setup = cls(name=data.get("name", _("Setup")))
        setup.uid = data["uid"]
        setup.rotary_enabled = data.get("rotary_enabled", False)
        setup.rotary_diameter = data.get("rotary_diameter", 25.0)
        setup.rotary_module_uid = data.get("rotary_module_uid")
        setup.stock_material_uid = data.get("stock_material_uid")
        setup.wcs = data.get("wcs")
        setup.stock_uids = list(data.get("stock_uids", []))
        setup.extra = extra
        return setup

    @property
    def workflows(self) -> list[Workflow]:
        """The document's workflows that reference this setup."""
        doc = self.doc
        if doc is None:
            return []
        return [
            workflow
            for workflow in doc.workflows
            if workflow.setup_uid == self.uid
        ]

    @property
    def stock_items(self) -> list[StockItem]:
        """The document's stock items referenced by this setup."""
        doc = self.doc
        if doc is None:
            return []
        by_uid = {item.uid: item for item in doc.stock_items}
        return [by_uid[uid] for uid in self.stock_uids if uid in by_uid]

    @property
    def workpieces(self) -> list[WorkPiece]:
        """The parts used by workflows that reference this setup."""
        seen: dict[str, WorkPiece] = {}
        for workflow in self.workflows:
            for workpiece in workflow.workpieces:
                seen.setdefault(workpiece.uid, workpiece)
        return list(seen.values())

    def set_name(self, name: str):
        """Sets the setup name.

        The ``name`` property sends ``renamed``; a rename is not a
        content change, so ``updated`` stays untouched.
        """
        self.name = name

    def set_stock_uids(self, uids: list[str]):
        """Sets the stock items this setup processes, by uid."""
        normalized = list(dict.fromkeys(uids))
        if self.stock_uids == normalized:
            return
        self.stock_uids = normalized
        self.updated.send(self)

    def add_stock_uid(self, uid: str):
        """Adds a stock item to this setup if it is not yet referenced."""
        if uid in self.stock_uids:
            return
        self.stock_uids.append(uid)
        self.updated.send(self)

    def remove_stock_uid(self, uid: str):
        """Removes a stock item reference from this setup."""
        if uid not in self.stock_uids:
            return
        self.stock_uids.remove(uid)
        self.updated.send(self)

    def set_rotary_enabled(self, enabled: bool):
        """Enable or disable rotary attachment mode."""
        if self.rotary_enabled == enabled:
            return
        self.rotary_enabled = enabled
        self.updated.send(self)

    def set_rotary_diameter(self, diameter: float):
        """Set the diameter of the object on the rotary attachment."""
        if self.rotary_diameter == diameter:
            return
        self.rotary_diameter = diameter
        self.updated.send(self)

    def set_rotary_module_uid(self, uid: str | None):
        if self.rotary_module_uid == uid:
            return
        self.rotary_module_uid = uid
        self.updated.send(self)

    def set_stock_material_uid(self, uid: str | None):
        """Set the stock material rendered for this rotary setup."""
        if self.stock_material_uid == uid:
            return
        self.stock_material_uid = uid
        self.updated.send(self)

    @property
    def stock_material(self) -> Material | None:
        """The Material selected as this setup's rotary stock, if any."""
        if not self.stock_material_uid:
            return None
        return get_context().material_mgr.get_material_or_none(
            self.stock_material_uid
        )

    def get_subtitle(self, rotary_module_name: str | None = None) -> str:
        """Returns a subtitle describing the setup type.

        Args:
            rotary_module_name: The name of the selected rotary module,
                if any. The caller is responsible for resolving the
                setup's ``rotary_module_uid`` to a name.

        Returns:
            A human-readable subtitle string (e.g. ``"Flat"`` or
            ``"Rotary · Chuck Rotary"``).
        """
        if not self.rotary_enabled:
            return _("Flat")
        if rotary_module_name:
            return _("Rotary · {name}").format(name=rotary_module_name)
        return _("Rotary")

    def set_wcs(self, wcs: str | None):
        if self.wcs == wcs:
            return
        self.wcs = wcs
        self.updated.send(self)

    def get_effective_wcs(self, machine) -> str:
        """Return this setup's WCS or the machine's active WCS."""
        return self.wcs if self.wcs else machine.active_wcs

    def mm_to_degrees(self, mm: float) -> float:
        """Convert surface mm to degrees for rotary axis."""
        if self.rotary_diameter <= 0:
            return 0.0
        circumference = self.rotary_diameter * math.pi
        return (mm / circumference) * 360.0
