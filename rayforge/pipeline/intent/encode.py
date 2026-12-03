"""Encoder stage builders for G-code and driver-native output."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

from raygeo.cnc.execution.specs import EncodeSpec
from raygeo.ops import Ops
from raygeo.ops.convert import (
    EncodeOutput,
    Encoder,
    GcodeSpec,
    PythonEncoder,
)

from ..artifact.encoded import EncodedOutput
from ..encode_inputs import build_gcode_spec
from .context import BuildContextMixin, hash_int
from .keys import job_encode_key, job_machinexform_key
from .machine_transform import machine_token_payload
from .validation import resolve_driver_cls

if TYPE_CHECKING:
    from raygeo.pipeline.request import NodeRequest

    from ...core.doc import Doc
    from ...machine.models.machine import Machine
    from .aggregate import WorkflowPlan

logger = logging.getLogger(__name__)


def approximate_job_ops(doc: Doc) -> Ops:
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


class EncodeStageMixin(BuildContextMixin):
    """Builds the encoder node, stage and token."""

    if TYPE_CHECKING:

        def _machine_transform_token(
            self, doc: Doc, workflow_plans: list[WorkflowPlan]
        ) -> int: ...

    def _build_encoder_node(
        self,
        doc: Doc,
        out: list[NodeRequest],
        workflow_plans: list[WorkflowPlan],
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
        token = self._encode_token(doc, workflow_plans)
        stage = self._encode_stage(doc)
        out.append(self._make_request(key, token, stage))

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
        approx_ops = approximate_job_ops(doc)
        return build_gcode_spec(machine, doc, approx_ops)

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

    def _encode_token(
        self, doc: Doc, workflow_plans: list[WorkflowPlan]
    ) -> int:
        """Compute the version token for the job encode node.

        Folds in the machine-transform node's token plus the encoder
        identity so the cache invalidates when either the machine
        transforms or the encoder config change.
        """
        payload = {
            "kind": "encode",
            "mxform_token": self._machine_transform_token(doc, workflow_plans),
            "machine": machine_token_payload(self._machine, doc),
        }
        return hash_int(payload)
