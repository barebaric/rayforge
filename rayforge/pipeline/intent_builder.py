"""
Intent construction for the raygeo-backed pipeline.

The :class:`IntentBuilder` walks a :class:`~rayforge.core.doc.Doc` and
produces a flat list of :class:`~raygeo.pipeline.request.NodeRequest`
objects with **stable keys** and **deterministic version tokens**.

Stable keys
-----------
* ``workpiece:{wp_uid}:{step_uid}``  — one compute node per
  workpiece / step pair.
* ``step:{step_uid}``  — one aggregate node per step that concatenates
  the workpiece compute outputs and applies per-step transformers.
* ``job``  — one final aggregate node linking all step outputs with
  job-level markers and machine parameters.

Version tokens
--------------
raygeo's cache is keyed by node key only; the ``version_token`` is the
sole invalidation signal.  Tokens are SHA-1 digests of a canonical
representation of the inputs that affect a node's output:

* **Compute tokens** hash
  ``(geometry_revision, step.params, transformer_params)``.
  For step scopes declaring a position-sensitive transformer (see
  :meth:`Step.is_position_sensitive`),
  ``transform_revision`` of the workpiece is folded into the token;
  otherwise it is omitted so pure moves do not invalidate workpiece
  compute results.

* **Aggregate tokens** hash
  ``(upstream compute tokens, placement, markers,
  transformer_params + position_sensitive())``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from gettext import gettext as _
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

import numpy as np
from raygeo.cnc.execution.specs import (
    AggregateGroup,
    AggregateInput,
    AggregateSpec,
    EncodeSpec,
    LinkMode,
    MachineParams,
    MachineTransformSpec,
    Marker,
    RotaryMappingSpec,
)
from raygeo.geo import Geometry, Matrix
from raygeo.ops import Ops
from raygeo.ops.convert import (
    EncodeOutput,
    Encoder,
    GcodeSpec,
    PythonEncoder,
)
from raygeo.ops.material.spec import (
    CylinderStock,
    FoldEntry,
    MaterialFoldSpec,
    PrismaticStock,
)
from raygeo.pipeline.request import NodeRequest
from raygeo.pipeline.stage import StageSpec

from ..machine.driver import find_driver_cls, get_driver_cls
from ..machine.driver.driver import Driver
from ..machine.driver.dummy import NoDeviceDriver
from ..machine.kinematic_math import KinematicMath
from ..machine.models.coordspace import MachineSpace
from ..machine.models.laser import LaserHead
from ..machine.models.rotary_module import RotaryMode, RotaryType
from .artifact.encoded import EncodedOutput
from .encode_inputs import build_gcode_spec
from .transformer import OpsTransformer
from .transformer.base import TransformerUnavailableError
from .transformer.registry import transformer_registry

if TYPE_CHECKING:
    from ..core.doc import Doc
    from ..core.setup import Setup
    from ..core.step import Step
    from ..core.stock import StockItem
    from ..core.workflow import Workflow
    from ..core.workpiece import WorkPiece
    from ..machine.models.machine import Machine

logger = logging.getLogger(__name__)


# Stable key formats.  Centralised here so the producer and the DOM
# reattachment map (see IntentController) always agree.
WORKPIECE_KEY_FMT = "workpiece:{wp_uid}:{step_uid}"
STEP_KEY_FMT = "step:{step_uid}"
COMMAND_KEY_FMT = "command:{step_uid}"
JOB_KEY = "job"
JOB_ENCODE_KEY = "job:encode"
JOB_MACHINEXFORM_KEY = "job:machinexform"
STOCK_KEY_FMT = "stock:{stock_uid}"


class PipelineConfigurationError(ValueError):
    """Job generation is impossible because of the machine or document
    configuration."""


class UnsupportedRotaryPanelOrientationError(PipelineConfigurationError):
    """Raised when rotary output is requested from a rotated panel.

    Raygeo's rotary stage maps the unrolled cylinder's Y coordinate
    before the world-to-machine transform. A rotated flat panel
    therefore cannot be composed with rotary mapping without changing
    which coordinate is treated as the circumference.
    """


class UnavailableDriverError(PipelineConfigurationError):
    """Raised when the machine's configured driver is not installed.

    Machines refer to their driver by class name. When that driver is
    unavailable, for example in a project saved with an add-on that is
    no longer installed or in a build without a built-in driver, job
    generation must fail: substituting the dummy driver would silently
    encode G-code for a machine that cannot consume it.
    """


def resolve_driver_cls(machine: Machine) -> type[Driver]:
    """Return the class of the machine's configured driver.

    Raises :class:`UnavailableDriverError` when the machine names a
    driver that is not registered, instead of silently substituting
    :class:`NoDeviceDriver`, which would make the machine a G-code
    machine with the wrong dialect.
    """
    driver_name = machine.driver_name
    if not driver_name:
        return NoDeviceDriver
    driver_cls = find_driver_cls(driver_name)
    if driver_cls is None:
        raise UnavailableDriverError(
            _(
                "The driver '{driver}' configured for machine '{machine}' "
                "is not available. Select an available driver for this "
                "machine."
            ).format(driver=driver_name, machine=machine.name)
        )
    return driver_cls


def validate_panel_configuration(machine: Machine, doc: Doc) -> None:
    """Reject combinations whose coordinate semantics are ambiguous."""
    if machine.panel.supports_rotary:
        return
    if not any(setup.rotary_enabled for setup in doc.setups):
        return
    raise UnsupportedRotaryPanelOrientationError(
        "Rotary setups require the Native panel orientation. "
        "Set Machine → Hardware → Panel Orientation to Native."
    )


def validate_machine_configuration(machine: Machine, doc: Doc) -> None:
    """Reject machine configurations that cannot produce a job."""
    resolve_driver_cls(machine)
    validate_panel_configuration(machine, doc)


def workpiece_key(wp_uid: str, step_uid: str) -> str:
    return WORKPIECE_KEY_FMT.format(wp_uid=wp_uid, step_uid=step_uid)


def parse_workpiece_key(key: str) -> tuple[str, str] | None:
    """Parse a ``workpiece:{wp_uid}:{step_uid}`` key.

    Returns ``(wp_uid, step_uid)`` or ``None`` if the key does not
    match the expected format.
    """
    if not key.startswith("workpiece:"):
        return None
    rest = key[len("workpiece:") :]
    idx = rest.find(":")
    if idx == -1 or rest.find(":", idx + 1) != -1:
        return None
    return (rest[:idx], rest[idx + 1 :])


def step_key(step_uid: str) -> str:
    return STEP_KEY_FMT.format(step_uid=step_uid)


def command_key(step_uid: str) -> str:
    """The compute node key of a geometry-less (workpiece-free) step."""
    return COMMAND_KEY_FMT.format(step_uid=step_uid)


def job_key() -> str:
    return JOB_KEY


def job_encode_key() -> str:
    return JOB_ENCODE_KEY


def job_machinexform_key() -> str:
    return JOB_MACHINEXFORM_KEY


def stock_key(stock_uid: str) -> str:
    return STOCK_KEY_FMT.format(stock_uid=stock_uid)


def parse_stock_key(key: str) -> str | None:
    """Parse a ``stock:{stock_uid}`` key.

    Returns the stock uid, or ``None`` if *key* does not match the
    expected format.
    """
    if not key.startswith("stock:"):
        return None
    rest = key[len("stock:") :]
    if not rest or ":" in rest:
        return None
    return rest


class IntentBuilder:
    """
    Builds a flat :class:`NodeRequest` list from a :class:`Doc`.

    The builder is stateless: each call to :meth:`build` produces a
    fresh, self-contained list suitable for wrapping in a raygeo
    :class:`Intent`.
    """

    def __init__(
        self,
        machine: Machine,
        generation_id: int = 0,
        loop: asyncio.AbstractEventLoop | None = None,
    ):
        self._machine = machine
        self._generation_id = generation_id
        self._loop = loop
        self._doc: Doc | None = None
        self._setup_uids: frozenset[str] | None = None

    @property
    def generation_id(self) -> int:
        return self._generation_id

    def build(
        self, doc: Doc, setup_uids: frozenset[str] | None = None
    ) -> list[NodeRequest]:
        """
        Walk *doc* and produce one NodeRequest per workpiece-step pair,
        one per step, and one final job aggregate.

        When *setup_uids* is given, only the workflows of those setups
        contribute nodes (used to run a subset of a multi-setup
        document).
        """
        validate_machine_configuration(self._machine, doc)
        self._doc = doc
        self._setup_uids = (
            frozenset(setup_uids) if setup_uids is not None else None
        )
        workflows = doc.workflows_in(self._setup_uids)
        nodes: list[NodeRequest] = []

        step_compute_inputs = self._build_compute_nodes(workflows, nodes)

        # Collect every workpiece compute key alongside its workpiece
        # so each stock fold node can depend on the workpiece compute
        # nodes whose world AABB intersects the stock.
        wp_compute_keys: list[tuple[str, WorkPiece]] = [
            (wp_key, wp)
            for inputs in step_compute_inputs.values()
            for wp_key, _token, wp in inputs
            if wp is not None
        ]
        self._build_stock_fold_nodes(doc, wp_compute_keys, nodes)
        self._build_rotary_fold_nodes(doc, wp_compute_keys, nodes)

        step_tokens = self._build_step_aggregates(
            workflows, step_compute_inputs, nodes
        )
        if step_tokens:
            self._build_job_node(doc, nodes, step_tokens)
            self._build_machine_transform_node(doc, nodes, step_tokens)
            self._build_encoder_node(doc, nodes, step_tokens)
        return nodes

    def _build_compute_nodes(
        self,
        workflows: list[Workflow],
        nodes: list[NodeRequest],
    ) -> dict[str, list[tuple[str, int, WorkPiece | None]]]:
        """Builds the compute node inputs of every visible step.

        Returns the upstream compute inputs per step uid.
        """
        step_compute_inputs: dict[
            str, list[tuple[str, int, WorkPiece | None]]
        ] = {}
        for workflow in workflows:
            workpieces = workflow.workpieces
            for step in workflow.steps:
                if not step.visible:
                    continue
                if not step.needs_workpieces:
                    step_compute_inputs[step.uid] = self._build_command_node(
                        step, nodes
                    )
                    continue
                step_workpieces = step.selected_workpieces(workpieces)
                if not step_workpieces:
                    logger.warning(
                        "Step %r matches none of its workflow's "
                        "workpieces (selected uids: %r); skipping it",
                        step.name,
                        step.workpiece_uids,
                    )
                    continue
                step_compute_inputs[step.uid] = self._build_workpiece_nodes(
                    step, step_workpieces, nodes
                )
        return step_compute_inputs

    def _build_step_aggregates(
        self,
        workflows: list[Workflow],
        step_compute_inputs: dict[
            str, list[tuple[str, int, WorkPiece | None]]
        ],
        nodes: list[NodeRequest],
    ) -> dict[str, int]:
        """Builds the per-step aggregate nodes and returns their tokens."""
        step_tokens: dict[str, int] = {}
        for workflow in workflows:
            for step in workflow.steps:
                if not step.visible:
                    continue
                upstream = step_compute_inputs.get(step.uid, [])
                if not upstream:
                    continue
                self._build_step_node(step, upstream, nodes)
                step_tokens[step.uid] = self._aggregate_token(step, upstream)
        return step_tokens

    # ------------------------------------------------------------------
    # Workpiece compute nodes
    # ------------------------------------------------------------------

    def _build_workpiece_nodes(
        self,
        step: Step,
        workpieces: Sequence[WorkPiece],
        out: list[NodeRequest],
    ) -> list[tuple[str, int, WorkPiece | None]]:
        """
        Append one compute NodeRequest per workpiece for *step* and
        return the list of ``(node_key, version_token, workpiece)``
        triples the step aggregate consumes.
        """
        pos_sensitive = step.is_position_sensitive()
        inputs: list[tuple[str, int, WorkPiece | None]] = []

        # Parallelise per-workpiece Part construction (rendering + image
        # preprocessing) when we have a reference to the TaskManager's
        # event loop and more than one workpiece.  The heavy work
        # (dithering, grayscale, auto-levels) delegates to
        # raygeo Rust code which releases the GIL, so threads yield
        # real parallelism.
        stages: list[StageSpec.Compute]
        loop = self._loop
        if loop is not None and len(workpieces) > 1:

            async def _gather():
                coros = [
                    loop.run_in_executor(
                        None,
                        self._wp_stage,
                        step,
                        wp,
                    )
                    for wp in workpieces
                ]
                return await asyncio.gather(*coros)

            future = asyncio.run_coroutine_threadsafe(_gather(), loop)
            stages = future.result()
        else:
            stages = [self._wp_stage(step, wp) for wp in workpieces]

        for wp, stage in zip(workpieces, stages):
            key = workpiece_key(wp.uid, step.uid)
            token = self._compute_token(step, wp, pos_sensitive)
            inputs.append((key, token, wp))
            out.append(self._make_request(key, token, stage))
        return inputs

    def _build_command_node(
        self,
        step: Step,
        out: list[NodeRequest],
    ) -> list[tuple[str, int, WorkPiece | None]]:
        """
        Append a single compute NodeRequest for a geometry-less *step*
        (``needs_workpieces == False``) and return its one-entry
        upstream list with a ``None`` workpiece.

        The node's output is independent of the layer's workpieces; it
        is aggregated like any other step input so the step keeps its
        exact position in the workflow.
        """
        key = command_key(step.uid)
        token = self._command_token(step)
        stage = self._command_stage(step)
        out.append(self._make_request(key, token, stage))
        return [(key, token, None)]

    def _command_stage(self, step: Step) -> StageSpec.Compute:
        """Build the compute stage for a geometry-less step."""
        part, payload = step.build_command_payload(self._machine)
        step.populate_payload(payload, self._machine)
        return StageSpec.Compute(part=part, params=payload)

    def _command_token(self, step: Step) -> int:
        payload = {
            "kind": "compute",
            "step_uid": step.uid,
            "step_params": step.get_cache_params(),
            "laser_params": _canonical(
                step.get_laser_cache_params(self._machine)
            ),
        }
        return _hash_int(payload)

    def _build_step_node(
        self,
        step: Step,
        upstream: list[tuple[str, int, WorkPiece | None]],
        out: list[NodeRequest],
    ) -> None:
        key = step_key(step.uid)
        token = self._aggregate_token(step, upstream)
        stage = self._step_stage(step, upstream)
        # The step aggregate output is only consumed by the job
        # aggregate during a single run, so it is not worth caching:
        # caching would retain a full extra copy of the step's command
        # buffer between builds.
        out.append(self._make_request(key, token, stage, cacheable=False))

    def _build_job_node(
        self,
        doc: Doc,
        out: list[NodeRequest],
        step_tokens: dict[str, int],
    ) -> None:
        key = job_key()
        token = self._job_token(doc, step_tokens)
        stage = self._job_stage(doc, step_tokens)
        # The job ops are the final pipeline output: the caller holds
        # them in the JobArtifact, so a cached copy would only retain
        # a duplicate of the job's command buffer between builds.
        out.append(self._make_request(key, token, stage, cacheable=False))

    def _build_machine_transform_node(
        self,
        doc: Doc,
        out: list[NodeRequest],
        step_tokens: dict[str, int],
    ) -> None:
        """Append the machine-transform compute node between the job
        aggregate and the encoder.

        This node consumes the job aggregate's world-space Ops and
        produces machine-space Ops by applying curve linearization,
        rotary axis mapping, world→machine coordinate transforms,
        WCS offsets, Z-flip, and AXIS_REPLACEMENT downstream.
        The encoder then reads from this node instead of directly
        from the job aggregate.
        """
        if self._machine is None:
            return
        key = job_machinexform_key()
        token = self._machine_transform_token(doc, step_tokens)
        stage = self._build_machine_transform_stage(doc)
        # The machine-space ops are consumed solely by the encoder
        # during the same run, so they are not cached: caching would
        # retain a full extra copy of the job's command buffer between
        # builds.
        out.append(self._make_request(key, token, stage, cacheable=False))

    def _build_encoder_node(
        self,
        doc: Doc,
        out: list[NodeRequest],
        step_tokens: dict[str, int],
    ) -> None:
        """Append the encoder compute node that consumes the
        machine-transform node's machine-space Ops and produces
        the machine code (G-code / vertex / texture).

        The encoder runs through raygeo's ``EncoderCompute`` stage.
        G-code machines use the native Rust ``GcodeSpec`` for their
        dialect; a driver that does not speak G-code has its own
        encoder wrapped in a :class:`PythonEncoder` so it runs under
        the GIL on a rayon worker thread — off the GTK main thread.
        """
        if self._machine is None:
            return
        key = job_encode_key()
        token = self._encode_token(doc, step_tokens)
        stage = self._encode_stage(doc)
        out.append(self._make_request(key, token, stage))

    # ------------------------------------------------------------------
    # Stock fold compute nodes
    # ------------------------------------------------------------------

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
        """Emit one ``MaterialFold`` compute node per visible stock item.

        Each fold node depends on every workpiece compute node whose
        world AABB intersects that stock's world AABB and whose
        workflows use the stock's setup. Stock items with no
        intersecting workpiece (nothing to fold) are skipped.
        """
        for stock_item in doc.stock_items:
            if not stock_item.visible:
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
            if not _aabb_intersects(stock_rect, wp_rect):
                continue
            placement = _workpiece_placement_matrix_obj(wp)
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
            placement = _workpiece_placement_matrix_obj(wp)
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

    # ------------------------------------------------------------------
    # Token computation
    # ------------------------------------------------------------------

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
        return _hash_int({"kind": "stock", "items": payload})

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
            "entries": _fold_entry_token_payload(entries),
        }
        return _hash_int(payload)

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
            "entries": _fold_entry_token_payload(entries),
        }
        return _hash_int(payload)

    def _compute_token(
        self, step: Step, wp: WorkPiece, pos_sensitive: bool
    ) -> int:
        payload = {
            "kind": "compute",
            "step_uid": step.uid,
            "wp_uid": wp.uid,
            "geo_rev": wp.geometry_revision,
            "wp_size": list(wp.size) if wp.size else [0, 0],
            "step_params": step.get_cache_params(),
            # The burn fluence model consumes the selected head's laser
            # physics; fold them in so a machine power/wavelength/spot
            # change invalidates the compute cache.
            "laser_params": _canonical(
                step.get_laser_cache_params(self._machine)
            ),
            "assembler_params": _canonical(self._assembler_params(step, wp)),
            "wpxf": _canonical(step.per_workpiece_transformers_dicts),
            "bidir_offset": self._bidir_offset_params(step),
        }
        if pos_sensitive:
            payload["xf_rev"] = wp.transform_revision
            payload["stock_rev"] = self._stock_revision()
        if step.uses_global_state and step.workflow:
            chain = [s for s in step.workflow.steps if s.uses_global_state]
            if step in chain:
                idx = chain.index(step)
                if idx > 0:
                    prev = chain[idx - 1]
                    payload["predecessor_token"] = self._compute_token(
                        prev, wp, prev.is_position_sensitive()
                    )
        return _hash_int(payload)

    def _aggregate_token(
        self,
        step: Step,
        upstream: list[tuple[str, int, WorkPiece | None]],
    ) -> int:
        # Fold the per-workpiece placement matrix and target dimensions
        # into the token. The aggregate applies the placement matrix
        # to the (possibly cached) workpiece compute output, so a move
        # that leaves the compute cache untouched must still invalidate
        # the aggregate — otherwise the cached step ops are displayed
        # at their previous world position. Geometry-less inputs have
        # no placement.
        placements: list[Any] = []
        for _k, _t, wp in upstream:
            if wp is None:
                placements.append({"matrix": None, "size": [0, 0]})
            else:
                placements.append(
                    {
                        "matrix": _workpiece_placement_matrix(wp),
                        "size": list(wp.size) if wp.size else [0, 0],
                    }
                )
        payload = {
            "kind": "step_aggregate",
            "step_uid": step.uid,
            "upstream": [[k, t] for k, t, _wp in upstream],
            "step_params": step.get_cache_params(),
            "spxf": _canonical(step.per_step_transformers_dicts),
            "wpxf": _canonical(step.per_workpiece_transformers_dicts),
            "position_sensitive": step.is_position_sensitive(),
            "placements": placements,
            # Transformer specs bake machine kinematics in at build
            # time (acceleration-aware merging, time estimates), so a
            # kinematics change must invalidate the aggregate cache.
            "machine": self._machine_params_payload(),
        }
        if step.is_position_sensitive():
            payload["stock_rev"] = self._stock_revision()
        return _hash_int(payload)

    def _job_token(self, doc: Doc, step_tokens: dict[str, int]) -> int:
        # The job aggregate concatenates the step aggregates' outputs
        # verbatim (identity placement at the job level). Its token
        # therefore folds in the per-step aggregate tokens so that any
        # upstream change (workpiece move, transformer edit, step
        # param change) propagates through to the job/encode cache.
        payload: dict[str, Any] = {
            "kind": "job",
            "steps": self._job_token_steps(doc, step_tokens),
        }
        return _hash_int(payload)

    @staticmethod
    def _job_token_steps(
        doc: Doc, step_tokens: dict[str, int]
    ) -> list[dict[str, Any]]:
        """The per-step payloads folded into the job token."""
        payloads = []
        for workflow in doc.workflows_in(None):
            for step in workflow.steps:
                if not step.visible or step.uid not in step_tokens:
                    continue
                payloads.append(
                    {
                        "step_uid": step.uid,
                        "step_token": step_tokens.get(step.uid, 0),
                        "step_params": step.get_cache_params(),
                        "spxf": _canonical(step.per_step_transformers_dicts),
                    }
                )
        return payloads

    # ------------------------------------------------------------------
    # Node construction
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Compute stage construction
    # ------------------------------------------------------------------

    def _wp_stage(self, step: Step, wp: WorkPiece) -> StageSpec.Compute:
        """
        Build a compute :class:`StageSpec.Compute` for the workpiece
        node by delegating to :meth:`Step.build_compute_payload`.

        Step kinds that wire a real raygeo assembler override
        ``build_compute_payload`` (e.g. :class:`ContourStep`,
        :class:`EngraveStep`) to return both the :class:`Part`
        (carrying vector geometry or an image source) and the
        :class:`ComputePayload` (carrying the assembler spec).

        Per-workpiece transformers (e.g. ``OverscanTransformer``,
        ``BidirScanOffsetTransformer``) are resolved into typed Rust
        specs and attached to the payload so the Rust compute stage
        applies them after assembly.
        """
        part, payload = step.build_compute_payload(self._machine, wp)
        step.populate_payload(payload, self._machine)
        payload.transformers = self._build_transformer_specs(
            step.per_workpiece_transformers_dicts,
            workpiece=wp,
            step=step,
        )

        if step.uses_global_state:
            workflow = step.workflow
            if workflow:
                chain = [s for s in workflow.steps if s.uses_global_state]
                if step in chain:
                    idx = chain.index(step)
                    if idx > 0:
                        prev = chain[idx - 1]
                        payload.state_source_keys = [
                            workpiece_key(wp.uid, prev.uid)
                        ]
        return StageSpec.Compute(part=part, params=payload)

    def _assembler_params(self, step: Step, wp: WorkPiece) -> Any:
        """
        Return a JSON-serialisable representation of the assembler spec
        parameters that the step resolves for its machine.

        Delegates to :meth:`Step.assembler_token_params`.  Returns
        :data:`None` when the step exposes no assembler params; the
        compute token is unaffected in that case.
        """
        try:
            return step.assembler_token_params(self._machine, wp)
        except Exception:
            logger.debug(
                "Step %s has no assembler token params",
                step.uid,
                exc_info=True,
            )
            return None

    # ------------------------------------------------------------------
    # Transformer spec construction
    # ------------------------------------------------------------------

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

    def _bidir_offset_params(self, step: Step) -> list[Any]:
        """The inputs of the bidirectional scan offset, which the
        compute stage applies through the per-workpiece transformers."""
        table = (
            [list(row) for row in self._machine.bidir_offset_table]
            if self._machine is not None
            else []
        )
        return [
            step.cut_speed,
            getattr(step, "bidir_x_offset_mm", 0.0),
            table,
        ]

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
        """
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

        return geos

    # ------------------------------------------------------------------
    # Step aggregate stage
    # ------------------------------------------------------------------

    def _step_stage(
        self,
        step: Step,
        upstream: list[tuple[str, int, WorkPiece | None]],
    ) -> StageSpec.Aggregate:
        """
        Build an aggregate :class:`StageSpec.Aggregate` for the step
        node.

        One :class:`AggregateGroup` per upstream workpiece compute node,
        wrapped by that workpiece's start / end markers.  Each input
        carries the workpiece's world placement matrix (scale normalised
        to ±1, sign preserved — absolute scale is handled via
        ``target_dimensions`` for scalable artifacts) and the
        workpiece's physical size as ``target_dimensions``.  Geometry-
        less inputs (``None`` workpiece) form a marker-less group with
        identity placement.

        Per-step transformers (e.g. ``MultiPassTransformer``,
        ``Optimize``) are resolved into typed Rust specs and attached
        to :attr:`AggregateSpec.transformers` so the Rust aggregate
        stage applies them after concatenation.  ``MachineParams`` is
        populated from the resolved machine so the aggregate's time
        estimate is correct.
        """
        groups: list[AggregateGroup] = []
        for wp_key, _token, wp in upstream:
            if wp is None:
                groups.append(
                    AggregateGroup(
                        start_markers=[],
                        inputs=[
                            AggregateInput(
                                source_key=wp_key,
                                placement_matrix=_IDENTITY_4X4,
                                uid=step.uid,
                            )
                        ],
                        end_markers=[],
                    )
                )
                continue
            placement = _workpiece_placement_matrix(wp)
            target = wp.size
            inp = AggregateInput(
                source_key=wp_key,
                placement_matrix=placement,
                uid=wp.uid,
                target_dimensions=target,
            )
            start = Marker.WorkpieceStart(uid=wp.uid, _tag=True)
            end = Marker.WorkpieceEnd(uid=wp.uid, _tag=True)
            link_mode = LinkMode.none()
            if step.uses_global_state and self._machine.has_z_axis:
                link_mode = LinkMode.sequential(
                    safe_z=getattr(step, "safe_z", 2.0)
                )
            groups.append(
                AggregateGroup(
                    start_markers=[start],
                    inputs=[inp],
                    end_markers=[end],
                    link_mode=link_mode,
                )
            )
        spec = AggregateSpec(
            wrap_start=[],
            groups=groups,
            wrap_end=[],
            machine=self._machine_params(),
            transformers=self._build_transformer_specs(
                step.per_step_transformers_dicts,
                step=step,
            ),
        )
        return StageSpec.Aggregate(spec=spec)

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

    # ------------------------------------------------------------------
    # Job aggregate stage
    # ------------------------------------------------------------------

    @staticmethod
    def _workflow_group(
        workflow: Workflow, step_tokens: dict[str, int]
    ) -> AggregateGroup | None:
        """One aggregate group per workflow, or None when it is empty."""
        step_inputs = [
            AggregateInput(
                source_key=step_key(step.uid),
                placement_matrix=_IDENTITY_4X4,
                uid=step.uid,
            )
            for step in workflow.steps
            if step.visible and step.uid in step_tokens
        ]
        if not step_inputs:
            return None
        return AggregateGroup(
            start_markers=[Marker.LayerStart(uid=workflow.uid, _tag=True)],
            inputs=step_inputs,
            end_markers=[Marker.LayerEnd(uid=workflow.uid, _tag=True)],
        )

    def _job_stage(
        self, doc: Doc, step_tokens: dict[str, int]
    ) -> StageSpec.Aggregate:
        """
        Build the final job aggregate :class:`StageSpec.Aggregate`.

        One :class:`AggregateGroup` per workflow, wrapped by
        ``LayerStart`` / ``LayerEnd`` markers keyed by the workflow's
        uid, containing one :class:`AggregateInput` per visible step
        in that workflow that has workpiece compute nodes upstream
        (i.e. is present in *step_tokens*). The whole aggregate is
        wrapped by ``JobStart`` / ``JobEnd`` markers. ``MachineParams``
        is populated from the resolved machine so the aggregate's time
        estimate is correct.
        """
        groups = [
            group
            for workflow in doc.workflows_in(self._setup_uids)
            for group in [self._workflow_group(workflow, step_tokens)]
            if group is not None
        ]
        spec = AggregateSpec(
            wrap_start=[Marker.JobStart(_tag=True)],
            groups=groups,
            wrap_end=[Marker.JobEnd(_tag=True)],
            machine=self._machine_params(),
        )
        return StageSpec.Aggregate(spec=spec)

    # ------------------------------------------------------------------
    # Encoder stage
    # ------------------------------------------------------------------

    def _encode_stage(self, doc: Doc) -> EncodeSpec:
        """Build the encoder :class:`EncodeSpec` for the job encode
        node.

        The encoder receives machine-space ops from the upstream
        ``job:machinexform`` node (the machine transform stage).
        G-code machines use the native Rust ``GcodeSpec`` for their
        dialect; a non-G-code driver keeps its own encoder, wrapped in
        a :class:`PythonEncoder`.
        """
        encoder = self._build_encoder(doc)
        return EncodeSpec(
            source_key=job_machinexform_key(), encoder=Encoder(encoder)
        )

    def _build_encoder(self, doc: Doc) -> Any:
        """Resolve the encoder for the configured machine.

        G-code drivers get the native ``GcodeSpec`` for their dialect,
        which raygeo's pipeline runs on a rayon thread without crossing
        the GIL. Drivers that do not speak G-code (e.g. Ruida) get a
        :class:`PythonEncoder` wrapping their own encoder until they are
        ported into raygeo.driver.

        The route is decided by the driver's G-code capability, never
        by the dialect alone: a driver that does not speak G-code
        (e.g. Ruida) must always use its own encoder, even when the
        machine still carries a leftover Grbl dialect (issue #420).

        A driver that is named in the machine configuration but not
        installed fails here instead of silently encoding G-code with
        the dummy driver.
        """
        machine = self._machine
        assert machine is not None

        driver_cls = resolve_driver_cls(machine)
        if driver_cls.uses_gcode:
            return self._gcode_encoder_spec(doc)

        return PythonEncoder(
            self._make_python_encoder_callable(machine, doc),
            "driver.encode",
        )

    def _gcode_encoder_spec(self, doc: Doc) -> GcodeSpec:
        """Build a native ``GcodeSpec`` for the machine's dialect.

        Receives machine-space ops from the upstream
        ``job:machinexform`` node and encodes them directly on a
        rayon thread without crossing the GIL.
        """
        machine = self._machine
        assert machine is not None
        # Build a minimal Ops with estimated extents so path variables
        # like ``job.extents[0..3]`` used in dialect templates are
        # populated with reasonable values.  The exact extents are
        # computed later from the real ops at encode time (the
        # machine-transform stage preserves bounding-box metadata).
        approx_ops = _approximate_job_ops(doc)
        return build_gcode_spec(machine, doc, approx_ops)

    def _build_machine_transform_stage(self, doc: Doc) -> MachineTransformSpec:
        """Build the :class:`MachineTransformSpec` for the machine-
        transform pipeline node.

        Collects the world→machine matrix, WCS offsets, and
        per-workflow rotary mapping config from the machine and
        document and packages them into a serialisable spec that the
        Rust ``MachineTransformCompute`` stage consumes.
        """
        machine = self._machine
        assert machine is not None

        space = MachineSpace.from_machine(machine)

        # World→machine 4x4 matrix. The document lives in WORLD space,
        # so the matrix is native (the panel rotation is a display
        # concern and never reaches the encoder).
        w2m = space.get_world_to_machine_matrix()

        # Default WCS command offset. While a pointer dry-run is
        # requested, the pointer offset is included so the pointer dot
        # traces the toolpath instead of the beam.
        pointer_offset = (
            machine.get_pointer_offset()
            if machine.pointer_job_shift_enabled
            else (0.0, 0.0)
        )
        default_wcs_offset = list(
            space.get_command_offset(
                wcs_offset=machine.get_active_wcs_offset(),
                wcs_is_workarea_origin=machine.wcs_origin_is_workarea_origin,
                extra_offset=pointer_offset,
            )
        )

        # Per-workflow WCS offsets, resolved through the workflow's
        # setup. Keyed by workflow uid: the aggregate wraps each
        # workflow's ops in markers carrying that uid.
        layer_wcs_offsets: list[tuple[str, list[float]]] = []
        for workflow in doc.workflows:
            setup = workflow.setup
            if setup is None:
                continue
            effective_wcs = setup.get_effective_wcs(machine)
            cmd_offset = space.get_command_offset(
                wcs_offset=machine.get_wcs_offset(effective_wcs),
                wcs_is_workarea_origin=machine.wcs_origin_is_workarea_origin,
                extra_offset=pointer_offset,
            )
            layer_wcs_offsets.append((workflow.uid, list(cmd_offset)))

        # Per-workflow rotary mappings.
        rotary_mappings = self._build_rotary_mappings(doc, machine)

        # Workflow-level post processors run last, in machine space.
        default_post_specs = self._build_post_processor_specs(
            machine.default_post_processors_dicts
        )
        layer_post_specs = [
            (workflow.uid, specs)
            for workflow in doc.workflows
            if workflow.post_processors_dicts
            for specs in [
                self._build_post_processor_specs(
                    workflow.post_processors_dicts,
                    fallback=machine.default_post_processors_dicts,
                )
            ]
            if specs
        ]

        return MachineTransformSpec(
            source_key=job_key(),
            linearize_curves=not machine.supports_curves,
            world_to_machine=w2m.tolist(),
            default_wcs_offset=default_wcs_offset,
            layer_wcs_offsets=layer_wcs_offsets,
            reverse_z=machine.reverse_z_axis,
            rotary_mappings=rotary_mappings,
            default_transformers=default_post_specs,
            layer_transformers=layer_post_specs,
        )

    def _build_post_processor_specs(
        self,
        transformer_dicts: list[dict[str, Any]],
        fallback: list[dict[str, Any]] | None = None,
    ) -> list[Any]:
        """Build specs for workflow-level post processors.

        The workflow's entries override the machine's default post
        processors per transformer name; machine defaults not
        overridden remain in effect. The result is the merged list of
        typed Rust specs, built through the same registry path as
        step-level transformers.
        """
        merged = _merge_post_processor_dicts(fallback or [], transformer_dicts)
        if not merged:
            return []
        return self._build_transformer_specs(merged)

    def _build_rotary_mappings(
        self,
        doc: Doc,
        machine: Machine,
    ) -> list:
        """Build per-workflow :class:`RotaryMappingSpec` entries.

        Every workflow of a rotary setup gets an entry keyed by the
        workflow's uid, since the aggregate marks each workflow's span
        with that uid.
        """
        mappings: list = []
        for setup in doc.setups:
            if not setup.rotary_enabled:
                continue
            module = machine.get_rotary_module_for_setup(setup)
            if module is None:
                continue

            diameter = setup.rotary_diameter
            gear_ratio = KinematicMath.gear_ratio(
                module.rotary_type == RotaryType.ROLLERS,
                diameter,
                module.roller_diameter,
            )

            # Extract axis position and cylinder direction.
            rot3 = module.transform[:3, :3].astype(np.float64).copy()
            for col in range(3):
                norm = np.linalg.norm(rot3[:, col])
                if norm > 1e-12:
                    rot3[:, col] /= norm

            mod_pos = module.transform[:3, 3].astype(np.float64)
            axis_position_3d = mod_pos + rot3 @ module.axis_position
            cylinder_dir = rot3[:, 0].copy()
            norm = np.linalg.norm(cylinder_dir)
            if norm > 1e-12:
                cylinder_dir /= norm

            if module.mode == RotaryMode.TRUE_4TH_AXIS:
                rotary_axis = module.axis.name
                replaced_axis = None
            else:
                rotary_axis = "Y"
                replaced_axis = module.axis.name
            for workflow in setup.workflows:
                mappings.append(
                    RotaryMappingSpec(
                        layer_uid=workflow.uid,
                        diameter=diameter,
                        gear_ratio=gear_ratio,
                        reverse=module.reverse_axis,
                        axis_position_3d=axis_position_3d.tolist(),
                        cylinder_dir=cylinder_dir.tolist(),
                        rotary_axis=rotary_axis,
                        replaced_axis=replaced_axis,
                        mm_per_rotation=module.mm_per_rotation,
                    )
                )
        return mappings

    def _make_python_encoder_callable(
        self, machine: Machine, doc: Doc
    ) -> Callable[[Any], Any]:
        """Build a Python callable ``(ops) -> EncodeOutput`` that
        invokes the driver-specific encoder directly on
        machine-space ops.

        The pre-processing transforms (linearization, rotary mapping,
        world→machine, WCS offset, Z-flip, AXIS_REPLACEMENT) are
        handled by the upstream machine-transform stage, so this
        callable only applies the final driver encoding step.
        """
        driver_cls = resolve_driver_cls(machine)
        driver_encoder = cast(Any, driver_cls).create_encoder(machine)

        def encode(ops: Any) -> EncodeOutput:
            encoded = driver_encoder.encode(ops, machine, doc)
            if not isinstance(encoded, EncodedOutput):
                raise TypeError(
                    "encoder must return EncodedOutput, "
                    f"got {type(encoded).__name__}"
                )
            return EncodeOutput.MachineCode(
                text=encoded.text,
                op_to_machine_code=encoded.op_map.op_to_machine_code_bytes,
                machine_code_to_op=encoded.op_map.machine_code_to_op_bytes,
            )

        return encode

    # ------------------------------------------------------------------
    # Encoder token
    # ------------------------------------------------------------------

    def _encode_token(self, doc: Doc, step_tokens: dict[str, int]) -> int:
        """Compute the version token for the job encode node.

        Folds in the machine-transform node's token plus the encoder
        identity so the cache invalidates when either the machine
        transforms or the encoder config change.
        """
        payload = {
            "kind": "encode",
            "mxform_token": self._machine_transform_token(doc, step_tokens),
            "machine": _machine_token_payload(self._machine, doc),
        }
        return _hash_int(payload)

    def _machine_transform_token(
        self, doc: Doc, step_tokens: dict[str, int]
    ) -> int:
        """Compute the version token for the machine-transform node.

        Folds in the job aggregate's token plus the machine identity
        (supports_curves, reverse_z, WCS config, rotary module config)
        so any change to the machine or job invalidates the cache.
        """
        payload = {
            "kind": "machine_transform",
            "job_token": self._job_token(doc, step_tokens),
            "machine": _machine_token_payload(self._machine, doc),
        }
        if self._machine is not None:
            cfg = _machine_transform_config_payload(self._machine, doc)
            payload.update(cfg)
        return _hash_int(payload)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _workpiece_placement_matrix(wp: WorkPiece) -> list[list[float]]:
    """
    Build the 4×4 placement matrix for a workpiece's aggregate input.

    The workpiece's world transform is decomposed and re-composed with
    the absolute scale normalised to ``1.0`` (the sign of the Y scale
    is preserved to keep flips).  Absolute scaling is handled by the
    aggregate via ``target_dimensions`` for scalable artifacts, so the
    placement matrix only carries translation, rotation, flip, and skew.
    """
    return _workpiece_placement_matrix_obj(wp).to_4x4_list()


def _workpiece_placement_matrix_obj(wp: WorkPiece) -> Matrix:
    """The workpiece world placement as a raygeo :class:`Matrix`.

    Scale-normalised like :func:`_workpiece_placement_matrix` so the
    fold placement only carries translation, rotation, flip, and skew;
    the fold operates in world mm, where the workpiece's source
    geometry already carries its true dimensions.
    """
    world = wp.get_world_transform()
    tx, ty, angle, _sx, sy, skew = world.decompose()
    return Matrix.compose(tx, ty, angle, 1.0, math.copysign(1.0, sy), skew)


def _fold_entry_token_payload(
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


def _aabb_intersects(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    """Return ``True`` if two AABBs ``(min_x, min_y, max_x, max_y)``
    overlap. Touching edges are not considered an intersection."""
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _canonical(obj: Any) -> Any:
    """
    Return *obj* in a form suitable for JSON round-tripping so that
    structurally-equal inputs produce identical serialisations.
    """
    try:
        return json.loads(json.dumps(obj, sort_keys=True, default=str))
    except (TypeError, ValueError):
        return str(obj)


def _hash_int(payload: Mapping[str, Any]) -> int:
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


# ----------------------------------------------------------------------
# Stage construction
# ----------------------------------------------------------------------
# Build raygeo :class:`StageSpec` instances for the step aggregate and
# job aggregate nodes.  The per-workpiece compute stage is built by
# :meth:`IntentBuilder._wp_stage`, which selects the assembler spec
# from the step's ``ASSEMBLER_NAME``.


_IDENTITY_4X4: list[list[float]] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


def _driver_uses_gcode(machine: Machine) -> bool:
    """Return True if the machine's driver consumes G-code.

    Mirrors the driver resolution of the Python encoder callable:
    an unset or unresolvable driver name falls back to
    :class:`NoDeviceDriver`, which is a G-code driver.
    """
    if not machine.driver_name:
        return NoDeviceDriver.uses_gcode
    try:
        driver_cls = get_driver_cls(machine.driver_name)
    except (ValueError, ImportError):
        return NoDeviceDriver.uses_gcode
    return driver_cls.uses_gcode


def _machine_token_payload(machine: Machine | None, doc: Doc) -> Any:
    """Build a JSON-serialisable representation of the machine
    identity for the encode token.

    Every field below is an input to `_build_machine_transform_stage`
    (via the world→machine matrix or the per-layer command offsets), so
    changing any of them must invalidate cached machine-space output.
    WCS offsets are scoped to the effective coordinate system of each
    layer, avoiding invalidation when an unrelated coordinate system is
    edited.
    """
    if machine is None:
        return None
    return {
        "driver_name": machine.driver_name,
        "active_wcs": machine.active_wcs,
        "gcode_precision": machine.gcode_precision,
        "supports_curves": machine.supports_curves,
        "supports_arcs": machine.supports_arcs,
        "reverse_z_axis": machine.reverse_z_axis,
        "max_cut_speed": machine.max_cut_speed,
        "max_travel_speed": machine.max_travel_speed,
        "acceleration": machine.acceleration,
        "axis_extents": list(machine.axis_extents),
        "work_margins": list(machine.work_margins),
        "origin": machine.origin.value,
        "reverse_x_axis": machine.reverse_x_axis,
        "reverse_y_axis": machine.reverse_y_axis,
        "wcs_origin_is_workarea_origin": (
            machine.wcs_origin_is_workarea_origin
        ),
        "workflow_wcs_offsets": {
            workflow.uid: list(
                machine.get_wcs_offset(
                    workflow.setup.get_effective_wcs(machine)
                )
            )
            for workflow in doc.workflows
            if workflow.setup is not None
        },
        "pointer_job_shift": machine.pointer_job_shift_enabled,
        "pointer_job_offset": (
            list(machine.get_pointer_offset())
            if machine.pointer_job_shift_enabled
            else [0.0, 0.0]
        ),
        "pointer_job_power_cap": machine.get_job_power_cap(),
    }


def _merge_post_processor_dicts(
    defaults: list[dict[str, Any]],
    overrides: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge machine-default post processors with workflow overrides.

    Overrides are keyed by transformer ``name`` and replace the
    matching default entry entirely (including its position), so a
    workflow can reconfigure or disable (``enabled: False``) a machine
    default. Defaults not overridden keep their original order,
    followed by any overrides that introduce new transformers.
    """
    merged: list[dict[str, Any]] = []
    override_by_name: dict[str, dict[str, Any]] = {
        d["name"]: d for d in overrides if isinstance(d.get("name"), str)
    }
    overridden: set[str] = set()
    for d in defaults:
        name = d.get("name")
        if isinstance(name, str) and name in override_by_name:
            merged.append(override_by_name[name])
            overridden.add(name)
        else:
            merged.append(d)
    for d in overrides:
        if d.get("name") not in overridden:
            merged.append(d)
    return merged


def _machine_transform_config_payload(
    machine: Machine, doc: Doc
) -> dict[str, Any]:
    """Build a JSON-serialisable payload of machine transform config
    for the machine-transform token."""

    payload: dict[str, Any] = {
        "wcs_origin_is_workarea_origin": machine.wcs_origin_is_workarea_origin,
        "active_wcs_offset": list(machine.get_active_wcs_offset()),
        "default_post_processors_dicts": _canonical(
            machine.default_post_processors_dicts
        ),
    }
    if machine.bed_mesh is not None:
        mesh = machine.bed_mesh
        payload["bed_mesh"] = _canonical(
            {
                "uid": mesh.uid,
                "heights": mesh.heights,
                "nx": mesh.nx,
                "ny": mesh.ny,
            }
        )
    for workflow in doc.workflows:
        if workflow.post_processors_dicts:
            payload[f"post_processors:{workflow.uid}"] = _canonical(
                workflow.post_processors_dicts
            )
    # Rotary module UIDs per workflow (to detect rotary config
    # changes).
    for workflow in doc.workflows:
        setup = workflow.setup
        if setup is None or not setup.rotary_enabled:
            continue
        module = machine.get_rotary_module_for_setup(setup)
        if module is None:
            continue
        payload[f"rotary:{workflow.uid}"] = {
            "module_uid": module.uid,
            "mode": module.mode.value,
            "axis": module.axis.name,
            "mm_per_rotation": module.mm_per_rotation,
            "diameter": setup.rotary_diameter,
            "roller_diameter": module.roller_diameter,
            "rotary_type": module.rotary_type.value,
            "reverse_axis": module.reverse_axis,
        }
    return payload


def _approximate_job_ops(doc: Doc) -> Ops:
    """Build a minimal Ops spanning the estimated job extents.

    Used by :meth:`IntentBuilder._grbl_encoder_spec` so that
    path variables like ``job.extents[0..3]`` are populated with
    reasonable values before the real ops are available from the
    pipeline.

    The extents are estimated from workpiece positions and sizes
    in world space.
    """
    xmin = ymin = float("inf")
    xmax = ymax = float("-inf")

    for wp in doc.all_workpieces:
        tx, ty = wp.pos
        sx, sy = wp.size if wp.size else (0, 0)
        if sx > 0 and sy > 0:
            xmin = min(xmin, tx)
            ymin = min(ymin, ty)
            xmax = max(xmax, tx + sx)
            ymax = max(ymax, ty + sy)

    if xmin == float("inf"):
        return Ops()

    ops = Ops()
    ops.job_start()
    ops.move_to(xmin, ymin, 0.0)
    ops.line_to(xmax, ymax, 0.0)
    ops.job_end()
    return ops
