from __future__ import annotations

import logging
from gettext import gettext as _
from typing import TYPE_CHECKING, Any, cast

from raygeo.geo import Geometry, Matrix
from raygeo.geo.types import Rect

from .color import ColorRGBA, hex_to_rgba, normalize_color
from .item import DocItem, VisibleMixin

if TYPE_CHECKING:
    from .asset import IAsset
    from .material import Material
    from .stock_asset import StockAsset

logger = logging.getLogger(__name__)


class StockItem(DocItem, VisibleMixin):
    """
    Represents an instance of a stock material in the document.

    It is a first-class document item that can be transformed. It references
    a StockAsset for its defining properties like geometry and material.
    """

    # Per-instance color override:
    #   COLOR_INHERIT (None) -> use the material's color (default)
    #   COLOR_NONE ("")      -> no color, even if the material defines one
    #   "#rrggbb"            -> explicit per-instance color
    COLOR_INHERIT: str | None = None
    COLOR_NONE = ""

    def __init__(self, stock_asset_uid: str, name: str = "Stock"):
        super().__init__(name=name)
        self.stock_asset_uid: str = stock_asset_uid
        self.color: str | None = self.COLOR_INHERIT
        # Whether this stock takes part in the generated job. Hiding it
        # (``visible``) only removes it from the canvas and the 3D
        # preview; disabling it removes it from the material fold and
        # from the boundary steps crop to. The two are separate so a
        # user can inspect the document without changing its output.
        self.enabled: bool = True
        self.extra: dict[str, Any] = {}

    def depends_on_asset(self, asset: IAsset) -> bool:
        """Checks if this stock item is an instance of the given asset."""
        return self.stock_asset_uid == asset.uid

    @property
    def stock_asset(self) -> StockAsset | None:
        """Retrieves the StockAsset this item is an instance of."""
        doc = self.doc
        if doc:
            return cast(
                "StockAsset | None",
                doc.get_asset_by_uid(self.stock_asset_uid),
            )
        return None

    @property
    def natural_size(self) -> tuple[float, float]:
        """
        Returns the natural size of the stock item, defined by its
        referenced StockAsset's geometry bounding box.
        """
        asset = self.stock_asset
        if asset:
            return asset.get_natural_size()
        return (1.0, 1.0)  # Fallback

    def get_local_bbox(self) -> Rect | None:
        """
        StockItems are geometrically defined as a unit square (0,0,1,1) that is
        scaled by their matrix, keeping mathematical consistency with
        WorkPieces.
        """
        return (0.0, 0.0, 1.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        """Serializes the StockItem to a dictionary."""
        result = {
            "uid": self.uid,
            "type": "stockitem",  # Discriminator for deserialization
            "name": self.name,
            "matrix": self.matrix.to_list(),
            "stock_asset_uid": self.stock_asset_uid,
            "visible": self.visible,
            "enabled": self.enabled,
        }
        # Only persist a non-inheriting color override.
        if self.color is not None:
            result["color"] = self.color
        result.update(self.extra)
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StockItem:
        """
        Deserializes a dictionary into a StockItem instance.
        Assumes the new format with 'stock_asset_uid'. Legacy file handling
        is performed in Doc.from_dict.
        """
        known_keys = {
            "uid",
            "type",
            "name",
            "matrix",
            "stock_asset_uid",
            "visible",
            "enabled",
            "color",
        }
        extra = {k: v for k, v in data.items() if k not in known_keys}

        new_item = cls(
            name=data.get("name", "Stock"),
            stock_asset_uid=data["stock_asset_uid"],
        )
        new_item.uid = data["uid"]
        new_item.matrix = Matrix.from_list(data["matrix"])
        new_item.visible = data.get("visible", True)
        new_item.enabled = data.get("enabled", True)
        new_item.color = data.get("color", cls.COLOR_INHERIT)
        new_item.extra = extra

        return new_item

    def duplicate(self) -> StockItem:
        """
        Creates a deep copy of this StockItem with a new UID.

        This also creates a duplicate of the associated StockAsset,
        ensuring the new item is completely independent.
        """
        from .stock_asset import StockAsset

        old_asset = self.stock_asset
        if old_asset:
            asset_dict = old_asset.to_dict()
            new_asset = StockAsset.from_dict(asset_dict)
            new_asset.uid = str(__import__("uuid").uuid4())
            new_asset.name = _("{name} (copy)").format(name=old_asset.name)
        else:
            new_asset = None

        item_dict = self.to_dict()
        new_item = StockItem.from_dict(item_dict)
        new_item.uid = str(__import__("uuid").uuid4())
        new_item.name = _("{name} (copy)").format(name=self.name)

        if new_asset:
            new_item.stock_asset_uid = new_asset.uid
            if self.doc:
                self.doc.add_asset(new_asset, silent=True)

        return new_item

    def set_name(self, name: str):
        """Setter method for use with undo commands.

        The ``name`` property sends ``renamed``; a rename is not a
        content change, so ``updated`` stays untouched.
        """
        self.name = name

    def set_enabled(self, enabled: bool):
        """Include or exclude this stock from the generated job.

        Disabling drops it from the material fold and from the boundary
        that cropping steps clip to. Hiding it (``set_visible``) only
        affects the canvas and the preview.
        """
        if self.enabled == enabled:
            return
        self.enabled = enabled
        self.updated.send(self)

    # --- Delegated Properties for backward compatibility and convenience ---

    @property
    def thickness(self) -> float | None:
        """Delegates thickness access to the StockAsset."""
        asset = self.stock_asset
        return asset.thickness if asset else None

    @property
    def material_uid(self) -> str | None:
        """Delegates material_uid access to the StockAsset."""
        asset = self.stock_asset
        return asset.material_uid if asset else None

    @property
    def geometry(self) -> Geometry:
        """Delegates geometry access to the StockAsset."""
        asset = self.stock_asset
        return asset.geometry if asset else Geometry()

    def get_world_geometry(self) -> Geometry:
        """
        Returns the geometry transformed to world space.
        """
        geo = self.geometry
        if geo.is_empty():
            return geo

        # Normalize the geometry to a 1x1 unit box at the origin (0,0).
        # This matches the DocItem architecture where local matrix
        # scale == physical size.
        min_x, min_y, max_x, max_y = geo.rect()
        width = max(max_x - min_x, 1e-9)
        height = max(max_y - min_y, 1e-9)

        norm_matrix = Matrix.scale(
            1.0 / width, 1.0 / height
        ) @ Matrix.translation(-min_x, -min_y)

        world_geo = geo.copy()
        world_transform = self.get_world_transform()

        # Combine normalizations with world transform before applying
        final_transform = world_transform @ norm_matrix
        world_geo.transform(final_transform)

        rect = world_geo.rect()
        logger.debug(
            "Stock.get_world_geometry: uid=%s, local_geo.rect=%s, "
            "world_transform scale=(%.2f, %.2f), world_rect=%s",
            self.uid,
            geo.rect() if geo else "None",
            world_transform.get_scale()[0] if world_transform else 0,
            world_transform.get_scale()[1] if world_transform else 0,
            rect,
        )
        return world_geo

    def get_world_rect_geometry(self) -> Geometry:
        """
        Returns a rectangle in world space based on the stock's dimensions.

        Creates a 1x1 unit rectangle and applies the world transform to
        properly handle rotation, shear, scale, and translation.
        """
        geo = Geometry()
        geo.move_to(0, 0)
        geo.line_to(1, 0)
        geo.line_to(1, 1)
        geo.line_to(0, 1)
        geo.close_path()

        world_transform = self.get_world_transform()
        geo.transform(world_transform)

        rect = geo.rect()
        logger.debug(
            "Stock.get_world_rect_geometry: uid=%s, "
            "world_transform scale=(%.2f, %.2f), world_rect=%s",
            self.uid,
            world_transform.get_scale()[0] if world_transform else 0,
            world_transform.get_scale()[1] if world_transform else 0,
            rect,
        )
        return geo

    @property
    def display_icon_name(self) -> str:
        """Delegates display_icon_name access to the StockAsset."""
        asset = self.stock_asset
        return asset.display_icon_name if asset else "error-symbolic"

    def get_default_size(
        self, _bounds_width: float = 0, _bounds_height: float = 0
    ) -> tuple[float, float]:
        """Delegates size calculation to the StockAsset."""
        asset = self.stock_asset
        if asset:
            return asset.get_natural_size()
        return 1.0, 1.0

    @property
    def material(self) -> Material | None:
        """
        Gets the Material object for this stock item via its StockAsset.

        Returns:
            Material instance or None if not set or not found
        """
        asset = self.stock_asset
        return asset.material if asset else None

    def set_color(self, color: str | None):
        """
        Sets the per-instance color override (None = inherit material).

        Colors are canonicalized with :func:`normalize_color`, the app's
        standard color normalizer, so any accepted CSS form becomes a
        ``#rrggbb`` hex value.
        """
        normalized = color
        if isinstance(color, str) and color != self.COLOR_NONE:
            normalized = normalize_color(color)
            if normalized is None:
                logger.warning("Ignoring invalid stock color %r", color)
                return
        if self.color != normalized:
            self.color = normalized
            self.updated.send(self)

    def get_effective_color(self) -> str | None:
        """
        Resolve the effective color for this stock item.

        Returns a normalized ``#rrggbb`` string when the item has a color,
        or None when it does not. Resolution order:
          1. explicit "no color" override
          2. explicit per-instance color
          3. the material's default color (None = material has none)
        """
        material = self.material
        if material is None:
            return None
        if self.color == self.COLOR_NONE:
            return None
        if self.color:
            return self.color
        return normalize_color(material.appearance.color)

    def get_effective_rgba(self) -> ColorRGBA | None:
        """The effective color as a render-ready RGBA tuple, or None."""
        color = self.get_effective_color()
        if not color:
            return None
        try:
            return hex_to_rgba(color)
        except ValueError:
            return None

    def get_natural_aspect_ratio(self) -> float | None:
        """
        Returns the aspect ratio of the stock's geometry bounding box
        from its StockAsset.
        """
        asset = self.stock_asset
        if not asset or asset.geometry.is_empty():
            return None
        w, h = asset.get_natural_size()
        return w / h if h > 1e-9 else None

    def get_current_aspect_ratio(self) -> float | None:
        """
        Returns the aspect ratio of the stock's current world-space size.
        """
        w, h = self.size
        return w / h if h > 1e-9 else None
