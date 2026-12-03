"""Shared build state and helpers for the intent stage builders."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from raygeo.cnc.execution.specs import MachineParams
from raygeo.geo import Geometry, Matrix
from raygeo.pipeline.request import NodeRequest

from ...machine.models.coordspace import MachineSpace
from ..transformer.base import TransformerUnavailableError
from ..transformer.registry import transformer_registry

if TYPE_CHECKING:
    import asyncio

    from ...core.doc import Doc
    from ...core.step import Step
    from ...core.workpiece import WorkPiece
    from ...machine.models.machine import Machine
    from ..transformer import OpsTransformer

logger = logging.getLogger(__name__)


def canonical(obj: Any) -> Any:
    """
    Return *obj* in a form suitable for JSON round-tripping so that
    structurally-equal inputs produce identical serialisations.
    """
    try:
        return json.loads(json.dumps(obj, sort_keys=True, default=str))
    except (TypeError, ValueError):
        return str(obj)


def hash_int(payload: Mapping[str, Any]) -> int:
    """
    Produce a 63-bit positive integer hash of *payload*.

    Uses SHA-1 of a canonical JSON encoding so the value is stable
    across Python processes (unlike :func:`hash`, which is randomised
    per process for strings).
    """
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    digest = hashlib.sha1(blob).digest()
    # Take the first 8 bytes, mask the sign bit.
    value = int.from_bytes(digest[:8], "big")
    return value & 0x7FFFFFFFFFFFFFFF


def workpiece_placement_matrix(wp: WorkPiece) -> list[list[float]]:
    """
    Build the 4×4 placement matrix for a workpiece's aggregate input.

    The workpiece's world transform is decomposed and re-composed with
    the absolute scale normalised to ``1.0`` (the sign of the Y scale
    is preserved to keep flips).  Absolute scaling is handled by the
    aggregate via ``target_dimensions`` for scalable artifacts, so the
    placement matrix only carries translation, rotation, flip, and skew.
    """
    return workpiece_placement_matrix_obj(wp).to_4x4_list()


def workpiece_placement_matrix_obj(wp: WorkPiece) -> Matrix:
    """The workpiece world placement as a raygeo :class:`Matrix`.

    Scale-normalised like :func:`workpiece_placement_matrix` so the
    fold placement only carries translation, rotation, flip, and skew;
    the fold operates in world mm, where the workpiece's source
    geometry already carries its true dimensions.
    """
    world = wp.get_world_transform()
    tx, ty, angle, _sx, sy, skew = world.decompose()
    return Matrix.compose(tx, ty, angle, 1.0, math.copysign(1.0, sy), skew)


class BuildContextMixin:
    """Shared helpers used by several intent stage builders."""

    _machine: Machine
    _generation_id: int
    _loop: asyncio.AbstractEventLoop | None
    _doc: Doc | None
    _setup_uids: frozenset[str] | None

    #: Memoised result of :meth:`_resolve_stock_geometries`. A builder is
    #: created per rebuild, so the cache lives exactly as long as the
    #: document state it was derived from. Resolving it on every call is
    #: wasteful: transformer specs are built once per workpiece compute
    #: node *and* once per step aggregate, so a five-step, twenty-part
    #: document rebuilt every stock rectangle over a hundred times.
    _stock_geometries_cache: list[Any] | None

    def _make_request(
        self, key: str, token: int, stage: Any, cacheable: bool = True
    ) -> NodeRequest:
        return NodeRequest(
            key=key,
            generation_id=self._generation_id,
            stage=stage,
            version_token=token,
            cacheable=cacheable,
        )

    def _stock_revision(self) -> int:
        """Hash of visible stock items' world transforms and asset UIDs.

        Ensures that moving, adding, or removing a stock item
        invalidates crop-dependent compute caches.
        """
        if self._doc is None:
            return 0
        payload = []
        for item in self._doc.stock_items:
            if not item.visible:
                continue
            payload.append(
                {
                    "uid": item.uid,
                    "matrix": item.matrix.to_list(),
                    "asset_uid": item.stock_asset_uid,
                }
            )
        return hash_int({"kind": "stock", "items": payload})

    def _machine_params(self) -> MachineParams:
        """Build :class:`MachineParams` from the resolved machine."""
        return MachineParams(
            default_feed_rate=float(self._machine.max_cut_speed),
            default_rapid_rate=float(self._machine.max_travel_speed),
            acceleration=float(self._machine.acceleration),
        )

    def _machine_params_payload(self) -> dict[str, float] | None:
        """The machine kinematics as a cache-token payload entry."""
        if self._machine is None:
            return None
        return {
            "max_cut_speed": float(self._machine.max_cut_speed),
            "max_travel_speed": float(self._machine.max_travel_speed),
            "acceleration": float(self._machine.acceleration),
        }

    def _build_transformer_specs(
        self,
        transformer_dicts: list[dict[str, Any]],
        *,
        workpiece: WorkPiece | None = None,
        step: Step | None = None,
    ) -> list[Any]:
        """Build typed Rust ``*Spec`` pyclasses from a list of
        serialised transformer dicts.

        Instantiates each enabled transformer via the registry and
        calls ``to_spec`` to produce the typed spec the Rust compute
        and aggregate stages consume.  ``workpiece`` is forwarded so
        that position-sensitive transformers (e.g. CropTransformer)
        can resolve their regions, and ``step`` provides the
        step-specific settings (see :meth:`_transformer_settings`).
        """
        transformers: list[OpsTransformer] = []
        for t_dict in transformer_dicts:
            if not t_dict.get("enabled", True):
                continue
            name = t_dict.get("name")
            if not name or not isinstance(name, str):
                continue
            cls = transformer_registry.get(name)
            if cls is None:
                logger.warning(
                    "Transformer %r not found in registry; skipping",
                    name,
                )
                continue
            try:
                transformers.append(cls.from_dict(t_dict))
            except Exception:
                logger.exception(
                    "Failed to instantiate transformer %r; skipping",
                    name,
                )
        if not transformers:
            return []
        stock = self._resolve_stock_geometries()
        settings = self._transformer_settings(step)

        specs: list = []
        for t in transformers:
            if not t.enabled:
                continue
            try:
                specs.append(
                    t.to_spec(
                        workpiece, stock, self._machine, settings=settings
                    )
                )
            except TransformerUnavailableError as exc:
                logger.warning(
                    "Transformer %s skipped: %s", type(t).__name__, exc
                )
            except Exception:
                logger.warning(
                    "Transformer %s could not build its spec; skipping",
                    type(t).__name__,
                    exc_info=True,
                )
        return specs

    def _transformer_settings(
        self, step: Step | None = None
    ) -> dict[str, Any] | None:
        """Return the settings dict forwarded to ``to_spec``.

        Currently this carries the ``driver_native_overscan`` flag so
        :class:`OverscanTransformer` can short-circuit when the
        machine driver handles overscan itself, the machine
        kinematics so acceleration-aware transformers (e.g. the
        scanline merging inside :class:`Optimize`) can build their
        specs from them, and the machine's bidirectional scan offset
        table. With a ``step`` it adds the step's speed, its own
        bidirectional scan offset for :class:`BidirScanOffsetTransformer`,
        and the laser power settings :class:`TabOpsTransformer` needs to
        apply reduced-power tabs.
        """
        settings: dict[str, Any] = {}
        if self._machine is not None:
            try:
                native = bool(self._machine.driver.native_overscan)
            except AttributeError:
                native = False
            settings.update(
                {
                    "driver_native_overscan": native,
                    "machine_max_cut_speed": self._machine.max_cut_speed,
                    "machine_max_travel_speed": (
                        self._machine.max_travel_speed
                    ),
                    "machine_acceleration": self._machine.acceleration,
                    "bidir_offset_table": [
                        list(row) for row in self._machine.bidir_offset_table
                    ],
                }
            )
        if step is not None:
            settings["cut_speed"] = step.cut_speed
            settings["power"] = getattr(step, "power", 1.0)
            settings["tab_power"] = getattr(step, "tab_power", 0.0)
            settings["bidir_x_offset_mm"] = getattr(
                step, "bidir_x_offset_mm", 0.0
            )
        return settings or None

    def _resolve_stock_geometries(self) -> list[Any] | None:
        """Return the world-space stock boundary geometries.

        Transformers such as CropTransformer use this to clip
        per-workpiece ops to the machine's work area or to explicit
        StockItems.

        Doc-owned :class:`StockItem` entries take precedence. The
        machine workarea rectangle is used as a fallback only when
        no doc stock exists.

        The result is resolved once per builder instance; see
        :attr:`_stock_geometries_cache`.
        """
        if self._stock_geometries_cache is not None:
            return self._stock_geometries_cache

        geos: list[Any] = []

        if self._doc is not None:
            for item in self._doc.stock_items:
                if not item.visible:
                    continue
                try:
                    geo = item.get_world_rect_geometry()
                except Exception:
                    logger.debug(
                        "Failed to resolve stock geometry for %s",
                        item.uid,
                        exc_info=True,
                    )
                    continue
                if geo is not None and not geo.is_empty():
                    geos.append(geo)

        if self._machine is not None and not geos:
            try:
                space = MachineSpace.from_machine(self._machine)
                wx, wy, w, h = space.get_workarea_world_rect()
                geo = Geometry()
                geo.move_to(wx, wy)
                geo.line_to(wx + w, wy)
                geo.line_to(wx + w, wy + h)
                geo.line_to(wx, wy + h)
                geo.close_path()
                geos.append(geo)
            except Exception:
                logger.debug(
                    "Failed to resolve machine workarea for stock",
                    exc_info=True,
                )

        self._stock_geometries_cache = geos
        return geos
