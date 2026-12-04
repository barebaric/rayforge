"""Material-fold stage builders for stock and rotary setups."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from raygeo.ops.material.spec import (
    CylinderStock,
    FoldEntry,
    MaterialFoldSpec,
    PrismaticStock,
)

from ...machine.models.laser import LaserHead
from .context import (
    BuildContextMixin,
    hash_int,
    workpiece_placement_matrix_obj,
)
from .keys import stock_key

if TYPE_CHECKING:
    from raygeo.pipeline.request import NodeRequest

    from ...core.doc import Doc
    from ...core.setup import Setup
    from ...core.stock import StockItem
    from ...core.workpiece import WorkPiece

logger = logging.getLogger(__name__)


def fold_entry_token_payload(
    entries: Sequence[FoldEntry],
) -> list[dict[str, Any]]:
    """Canonical per-entry fold inputs for a fold node's version token.

    The fold bakes each entry's world placement into the stock's
    surface map. A pure move does not invalidate the upstream compute
    token for non-position-sensitive steps, so the placement has to be
    part of the fold token; otherwise a moved workpiece keeps its old
    burn position until some unrelated stock edit forces a re-fold.
    Entries are sorted by source key so the token is independent of
    the upstream node ordering.
    """
    return [
        {
            "source_key": entry.source_key,
            "placement": entry.placement.to_4x4_list(),
        }
        for entry in sorted(entries, key=lambda e: e.source_key)
    ]


def aabb_intersects(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    """Return ``True`` if two AABBs ``(min_x, min_y, max_x, max_y)``
    overlap. Touching edges are not considered an intersection."""
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


class FoldStageMixin(BuildContextMixin):
    """Builds stock and rotary material-fold nodes."""

    def _workpiece_world_aabb(
        self, wp: WorkPiece
    ) -> tuple[float, float, float, float] | None:
        """The workpiece's world-space AABB for fold dependency wiring.

        Uses the resolved world geometry when available (vector
        workpieces). Image/raster workpieces carry no vector geometry
        (``get_world_geometry`` returns ``None``), so their AABB is
        derived from the workpiece ``size`` transformed into world
        space via its world transform. Returns ``None`` when neither
        yields a usable rect (no geometry and no size).
        """
        geo = wp.get_world_geometry()
        if geo is not None and not geo.is_empty():
            return geo.rect()
        if not wp.size:
            return None
        w, h = wp.size
        if w <= 0 or h <= 0:
            return None
        world = wp.get_world_transform()
        corners = [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)]
        pts = [world.transform_point(x, y) for x, y in corners]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))

    def _active_laser_physics(self) -> tuple[float, float]:
        """The active laser's ``(wavelength_nm, max_power_watts)``.

        Used as provenance for the fold's surface map: the renderer
        looks up the material's absorption coefficient for this
        wavelength's band. Falls back to ``(0, 0)`` (unconfigured) when
        the machine has no laser head, so the renderer falls back to
        full absorption.
        """
        if self._machine is None:
            return (0.0, 0.0)
        for head in self._machine.heads:
            if isinstance(head, LaserHead):
                return (
                    head.effective_wavelength_nm(),
                    head.effective_max_power_watts(),
                )
        return (0.0, 0.0)

    def _build_stock_fold_nodes(
        self,
        doc: Doc,
        wp_compute_keys: list[tuple[str, WorkPiece]],
        out: list[NodeRequest],
    ) -> None:
        """Emit one ``MaterialFold`` compute node per enabled stock item.

        Each fold node depends on every workpiece compute node whose
        world AABB intersects that stock's world AABB and whose
        workflows use the stock's setup. Stock items with no
        intersecting workpiece (nothing to fold) are skipped.

        Visibility is not consulted: hiding a stock item removes it
        from the canvas, not from the job.
        """
        for stock_item in doc.stock_items:
            if not stock_item.enabled:
                continue
            setup = next(
                (
                    setup
                    for setup in doc.setups
                    if stock_item.uid in setup.stock_uids
                ),
                None,
            )
            if setup is None:
                candidates = wp_compute_keys
            else:
                allowed = {wp.uid for wp in setup.workpieces}
                candidates = [
                    (key, wp)
                    for key, wp in wp_compute_keys
                    if wp.uid in allowed
                ]
            self._build_stock_fold_node(stock_item, candidates, out)

    def _build_stock_fold_node(
        self,
        stock_item: StockItem,
        wp_compute_keys: list[tuple[str, WorkPiece]],
        out: list[NodeRequest],
    ) -> None:
        """Emit a ``stock:{uid}`` fold node for one stock item."""
        stock_geo = stock_item.get_world_rect_geometry()
        if stock_geo is None or stock_geo.is_empty():
            return
        stock_rect = stock_geo.rect()
        thickness = stock_item.thickness
        if thickness is None or thickness <= 0:
            return
        stock_polygons = stock_geo.to_polygons()

        entries: list[FoldEntry] = []
        for wp_key, wp in wp_compute_keys:
            wp_rect = self._workpiece_world_aabb(wp)
            if wp_rect is None:
                continue
            if not aabb_intersects(stock_rect, wp_rect):
                continue
            placement = workpiece_placement_matrix_obj(wp)
            entries.append(
                FoldEntry(
                    source_key=wp_key,
                    placement=placement,
                    effects=[],  # filled at runtime by MaterialFoldCompute
                )
            )

        if not entries:
            return

        key = stock_key(stock_item.uid)
        token = self._stock_fold_token(stock_item, entries)
        wavelength_nm, max_power_watts = self._active_laser_physics()
        spec = MaterialFoldSpec(
            stock=PrismaticStock(
                polygons=stock_polygons,
                thickness=thickness,
            ),
            entries=entries,
            wavelength_nm=wavelength_nm,
            max_power_watts=max_power_watts,
        )
        # The MaterialFoldSpec is passed directly as the node's stage.
        out.append(self._make_request(key, token, spec))

    def _build_rotary_fold_nodes(
        self,
        doc: Doc,
        wp_compute_keys: list[tuple[str, WorkPiece]],
        out: list[NodeRequest],
    ) -> None:
        """Emit one ``MaterialFold`` compute node per rotary setup.

        Rotary stock folds in unrolled space: world x is the axial
        coordinate, world y the arc length around the circumference,
        centered on the machine origin. The fold domain spans the
        rotary module's maximum workpiece length; renderers map their
        (possibly shorter) cylinder through the returned grid.
        """
        for setup in doc.setups:
            if not setup.rotary_enabled or setup.rotary_diameter <= 0:
                continue
            module = self._machine.get_rotary_module_for_setup(setup)
            if module is None:
                logger.warning(
                    "Rotary setup %r has no rotary module on the "
                    "machine; skipping its burn fold",
                    setup.name,
                )
                continue
            self._build_rotary_fold_node(
                setup,
                float(module.max_workpiece_length),
                {wp.uid: key for key, wp in wp_compute_keys},
                out,
            )

    def _build_rotary_fold_node(
        self,
        setup: Setup,
        max_length: float,
        keys_by_wp_uid: dict[str, str],
        out: list[NodeRequest],
    ) -> None:
        """Emit a ``stock:{setup.uid}`` fold node for one rotary setup.

        Every workpiece used by the setup's workflows with a compute
        node contributes an entry — no AABB gate: image workpieces may
        not resolve world geometry outside rendering, and the fold's
        raster sampling is harmless for entries that miss the unrolled
        domain.
        """
        diameter = float(setup.rotary_diameter)
        circumference = math.pi * diameter

        entries: list[FoldEntry] = []
        for wp in setup.workpieces:
            wp_key = keys_by_wp_uid.get(wp.uid)
            if wp_key is None:
                continue
            placement = workpiece_placement_matrix_obj(wp)
            entries.append(
                FoldEntry(
                    source_key=wp_key,
                    placement=placement,
                    effects=[],  # filled at runtime by MaterialFoldCompute
                )
            )

        if not entries:
            logger.debug(
                "Rotary setup %r: no workpiece compute nodes; skipping fold",
                setup.name,
            )
            return

        key = stock_key(setup.uid)
        token = self._rotary_fold_token(setup, max_length, entries)
        wavelength_nm, max_power_watts = self._active_laser_physics()
        spec = MaterialFoldSpec(
            stock=CylinderStock(diameter=diameter, length=max_length),
            entries=entries,
            wavelength_nm=wavelength_nm,
            max_power_watts=max_power_watts,
        )
        logger.info(
            "Emitting burn fold for rotary setup %r (domain %.0fx%.0f mm,"
            " %d entr%s)",
            setup.name,
            max_length,
            circumference,
            len(entries),
            "y" if len(entries) == 1 else "ies",
        )
        # The MaterialFoldSpec is passed directly as the node's stage.
        out.append(self._make_request(key, token, spec))

    def _stock_fold_token(
        self, stock_item: StockItem, entries: Sequence[FoldEntry]
    ) -> int:
        """Version token for a stock fold node.

        Folds in stock identity, world transform, thickness, and every
        entry's source key plus world placement. The placements are
        part of the fold input even when the upstream compute tokens
        are unchanged: a pure move does not invalidate a
        non-position-sensitive step's compute result, but the fold
        bakes the placement into the surface map.
        """
        thickness = stock_item.thickness
        payload = {
            "kind": "stock_fold",
            "stock_uid": stock_item.uid,
            "stock_asset_uid": stock_item.stock_asset_uid,
            "stock_matrix": stock_item.matrix.to_list(),
            "thickness": thickness if thickness is not None else 0.0,
            "entries": fold_entry_token_payload(entries),
        }
        return hash_int(payload)

    def _rotary_fold_token(
        self,
        setup: Setup,
        max_length: float,
        entries: Sequence[FoldEntry],
    ) -> int:
        """Version token for a rotary setup's fold node.

        Folds in the setup identity, diameter, and fold-domain length
        plus every entry's source key and world placement. As with
        flat stocks, placements must invalidate the fold cache even
        when a pure move leaves the upstream compute tokens unchanged.
        """
        payload = {
            "kind": "stock_fold_rotary",
            "setup_uid": setup.uid,
            "diameter": float(setup.rotary_diameter),
            "length": max_length,
            "entries": fold_entry_token_payload(entries),
        }
        return hash_int(payload)
