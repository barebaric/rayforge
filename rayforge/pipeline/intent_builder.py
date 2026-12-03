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

This module only orchestrates those stages and re-exports the public
names for backward compatibility.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from raygeo.pipeline.request import NodeRequest

from .intent.aggregate import AggregateStageMixin
from .intent.compute import ComputeStageMixin
from .intent.context import (
    _canonical,
    _hash_int,
    _workpiece_placement_matrix,
    _workpiece_placement_matrix_obj,
)
from .intent.encode import EncodeStageMixin, _approximate_job_ops
from .intent.folds import (
    FoldStageMixin,
    _aabb_intersects,
    _fold_entry_token_payload,
)
from .intent.keys import (
    COMMAND_KEY_FMT,
    JOB_ENCODE_KEY,
    JOB_KEY,
    JOB_MACHINEXFORM_KEY,
    STEP_KEY_FMT,
    STOCK_KEY_FMT,
    WORKPIECE_KEY_FMT,
    command_key,
    job_encode_key,
    job_key,
    job_machinexform_key,
    parse_command_key,
    parse_step_key,
    parse_stock_key,
    parse_workpiece_key,
    step_key,
    stock_key,
    workpiece_key,
)
from .intent.machine_transform import (
    MachineTransformStageMixin,
    _machine_token_payload,
    _machine_transform_config_payload,
    _merge_post_processor_dicts,
)
from .intent.validation import (
    PipelineConfigurationError,
    UnavailableDriverError,
    UnsupportedRotaryPanelOrientationError,
    _driver_uses_gcode,
    resolve_driver_cls,
    validate_machine_configuration,
    validate_panel_configuration,
)

if TYPE_CHECKING:
    import asyncio

    from ..core.doc import Doc
    from ..core.workpiece import WorkPiece
    from ..machine.models.machine import Machine

logger = logging.getLogger(__name__)

__all__ = [
    "COMMAND_KEY_FMT",
    "JOB_ENCODE_KEY",
    "JOB_KEY",
    "JOB_MACHINEXFORM_KEY",
    "STEP_KEY_FMT",
    "STOCK_KEY_FMT",
    "WORKPIECE_KEY_FMT",
    "IntentBuilder",
    "PipelineConfigurationError",
    "UnavailableDriverError",
    "UnsupportedRotaryPanelOrientationError",
    "_aabb_intersects",
    "_approximate_job_ops",
    "_canonical",
    "_driver_uses_gcode",
    "_fold_entry_token_payload",
    "_hash_int",
    "_machine_token_payload",
    "_machine_transform_config_payload",
    "_merge_post_processor_dicts",
    "_workpiece_placement_matrix",
    "_workpiece_placement_matrix_obj",
    "command_key",
    "job_encode_key",
    "job_key",
    "job_machinexform_key",
    "parse_command_key",
    "parse_step_key",
    "parse_stock_key",
    "parse_workpiece_key",
    "resolve_driver_cls",
    "step_key",
    "stock_key",
    "validate_machine_configuration",
    "validate_panel_configuration",
    "workpiece_key",
]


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
