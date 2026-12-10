"""
Intent construction for the raygeo-backed pipeline.

The :class:`IntentBuilder` walks a :class:`~rayforge.core.doc.Doc` and
produces a flat list of :class:`~raygeo.pipeline.request.NodeRequest`
objects with **stable keys** and **deterministic version tokens**.

The stage builders live in the :mod:`rayforge.pipeline.intent` package:

* :mod:`.keys` — node-key formats and builders.
* :mod:`.validation` — machine/driver validation.
* :mod:`.context` — shared build state and token helpers.
* :mod:`.compute` — one compute node per workpiece / step pair.
* :mod:`.folds` — stock and rotary material-fold nodes.
* :mod:`.aggregate` — step and job aggregate nodes.
* :mod:`.machine_transform` — the machine-transform node.
* :mod:`.encode` — the encoder node.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raygeo.geo import Geometry
from raygeo.pipeline.request import NodeRequest

from .intent.aggregate import AggregateStageMixin
from .intent.compute import ComputeStageMixin
from .intent.encode import EncodeStageMixin
from .intent.folds import FoldStageMixin
from .intent.machine_transform import MachineTransformStageMixin
from .intent.validation import validate_machine_configuration

if TYPE_CHECKING:
    import asyncio

    from ..core.doc import Doc
    from ..core.workpiece import WorkPiece
    from ..machine.models.machine import Machine


class IntentBuilder(
    ComputeStageMixin,
    FoldStageMixin,
    AggregateStageMixin,
    MachineTransformStageMixin,
    EncodeStageMixin,
):
    """
    Builds a flat :class:`NodeRequest` list from a :class:`Doc`.

    Each stage builder is a mixin in :mod:`rayforge.pipeline.intent`;
    this class only orchestrates them in dependency order. The builder
    is stateless apart from the immutable machine context: each call
    to :meth:`build` produces a fresh, self-contained list suitable
    for wrapping in a raygeo :class:`Intent`.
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
        self._stock_geometries_cache: list[Geometry] | None = None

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

        runs = self._build_compute_nodes(workflows, nodes)

        # Collect every workpiece compute key alongside its workpiece
        # so each stock fold node can depend on the workpiece compute
        # nodes whose world AABB intersects the stock. A step that runs
        # for the same part more than once shares one compute node, so
        # the keys are deduplicated.
        wp_compute_keys: list[tuple[str, WorkPiece]] = list(
            {
                wp_key: wp
                for run in runs
                for wp_key, _token, wp in run.inputs
                if wp is not None
            }.items()
        )
        self._build_stock_fold_nodes(doc, wp_compute_keys, nodes)
        self._build_rotary_fold_nodes(doc, wp_compute_keys, nodes)

        step_runs = self._build_step_aggregates(runs, nodes)
        if step_runs:
            self._build_job_node(doc, nodes, step_runs)
            self._build_machine_transform_node(doc, nodes, step_runs)
            self._build_encoder_node(doc, nodes, step_runs)
        return nodes
