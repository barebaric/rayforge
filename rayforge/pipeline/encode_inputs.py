"""
Helpers that turn Rayforge domain models into encoder inputs.

The encoders themselves live in ``raygeo.ops.convert``. This module is
the one place that converts ``Machine``, ``Doc`` and the dialect into
the plain, JSON-serialisable data those encoders accept, plus the
convenience entry points used where Rayforge needs a one-off encode
(framing, tests).

No domain model objects cross the Python/Rust boundary — only primitive
types in JSON-serialisable dicts.
"""

import json
import logging
from typing import TYPE_CHECKING, Any

from raygeo.ops import Ops
from raygeo.ops.convert import Encoder, GcodeDialectSpec, GcodeSpec

from ..machine.models.laser import LaserHead
from ..machine.models.macro import MacroTrigger
from .artifact.encoded import EncodedOutput, MachineCodeOpMap

if TYPE_CHECKING:
    from ..core.doc import Doc
    from ..machine.models.dialect import GcodeDialect
    from ..machine.models.machine import Machine

logger = logging.getLogger(__name__)


def _repr_val(v: float) -> str:
    """Format a float the same way Python's TemplateFormatter does
    (using repr) so path_vars match the old behaviour exactly."""
    return repr(v)


# ── Dialect conversion ───────────────────────────────────────────


def dialect_to_spec(
    dialect: "GcodeDialect", machine: "Machine"
) -> GcodeDialectSpec:
    """Convert a `GcodeDialect` dataclass to a typed
    ``GcodeDialectSpec`` pyclass instance."""
    return GcodeDialectSpec(
        laser_on=dialect.laser_on,
        laser_off=dialect.laser_off,
        focus_laser_on=dialect.focus_laser_on,
        tool_change=dialect.tool_change,
        set_speed=dialect.set_speed,
        travel_move=dialect.travel_move,
        linear_move=dialect.linear_move,
        arc_cw=dialect.arc_cw,
        arc_ccw=dialect.arc_ccw,
        bezier_cubic=dialect.bezier_cubic or "",
        air_assist_on=dialect.air_assist_on,
        air_assist_off=dialect.air_assist_off,
        spindle_on_cw=dialect.spindle_on_cw,
        spindle_on_ccw=dialect.spindle_on_ccw,
        spindle_off=dialect.spindle_off,
        coolant_flood=dialect.coolant_flood,
        coolant_mist=dialect.coolant_mist,
        coolant_off=dialect.coolant_off,
        dwell=dialect.dwell,
        preamble=dialect.preamble,
        postscript=dialect.postscript,
        inject_wcs_after_preamble=dialect.inject_wcs_after_preamble,
        can_g0_with_speed=dialect.can_g0_with_speed,
        omit_unchanged_coords=dialect.omit_unchanged_coords,
        continuous_laser_mode=dialect.continuous_laser_mode,
        modal_feedrate=dialect.modal_feedrate,
        gcode_precision=machine.gcode_precision,
    )


# ── Path variable resolution ─────────────────────────────────────


def _build_machine_path_vars(machine: "Machine") -> dict[str, str]:
    """Static path variables that never change during encoding."""
    wcs_offset = machine.get_job_wcs_offset(machine.get_active_wcs_offset())
    ax_w, ax_h = machine.axis_extents
    return {
        "machine.name": machine.name,
        "machine.active_wcs": machine.active_wcs,
        "machine.axis_extents[0]": _repr_val(ax_w),
        "machine.axis_extents[1]": _repr_val(ax_h),
        "wcs_offset[0]": _repr_val(wcs_offset[0]),
        "wcs_offset[1]": _repr_val(wcs_offset[1]),
        "wcs_offset[2]": _repr_val(wcs_offset[2]),
    }


def _build_job_path_vars(ops: Ops, doc: "Doc") -> dict[str, str]:
    """Job-level path variables (depend on ops extents and doc name)."""
    xmin, ymin, xmax, ymax = ops.rect()
    counter = str(doc.job_counter.counter.current) if doc else ""
    return {
        "doc.name": doc.name if doc else "",
        "counter": counter,
        "job.counter": counter,
        "job.extents[0]": _repr_val(xmin),
        "job.extents[1]": _repr_val(ymin),
        "job.extents[2]": _repr_val(xmax),
        "job.extents[3]": _repr_val(ymax),
    }


def _build_workflow_path_vars_for_doc(
    doc: "Doc", machine: "Machine"
) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    if not doc:
        return result
    for workflow in doc.workflows:
        setup = workflow.setup
        if setup is None:
            continue
        wcs = setup.get_effective_wcs(machine)
        wcs_offset = machine.get_job_wcs_offset(machine.get_wcs_offset(wcs))
        result[workflow.uid] = {
            "layer.name": setup.name,
            "workflow.name": workflow.name,
            "wcs_offset[0]": _repr_val(wcs_offset[0]),
            "wcs_offset[1]": _repr_val(wcs_offset[1]),
            "wcs_offset[2]": _repr_val(wcs_offset[2]),
        }
    return result


def _build_workpiece_path_vars_for_doc(
    doc: "Doc",
) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    if not doc:
        return result
    for wp in doc.all_workpieces:
        pos = wp.pos
        size = wp.size
        counter = doc.job_counter.counter.value_at(wp.variable_offset)
        result[wp.uid] = {
            "workpiece.name": wp.name,
            "workpiece.counter": str(counter),
            "workpiece.pos[0]": _repr_val(pos[0]),
            "workpiece.pos[1]": _repr_val(pos[1]),
            "workpiece.size[0]": _repr_val(size[0]),
            "workpiece.size[1]": _repr_val(size[1]),
        }
    return result


# ── Macro table ───────────────────────────────────────────────────


def _macro_dict(macro) -> dict | None:
    """The JSON form of one macro, or None when it is unset."""
    if macro is None:
        return None
    return {
        "name": macro.name,
        "code": macro.code,
        "enabled": macro.enabled,
    }


def _merged_macros(macros: list) -> dict | None:
    """Merges several trigger macros into one, preserving their order."""
    active = [m for m in macros if m is not None and m.enabled]
    if not active:
        return None
    if len(active) == 1:
        return _macro_dict(active[0])
    return {
        "name": active[0].name,
        "code": [line for m in active for line in (m.code or [])],
        "enabled": True,
    }


def _span_hook_maps(
    doc: "Doc | None", hooks: dict
) -> tuple[dict[str, dict | None], dict[str, dict | None]]:
    """Builds the per-workflow overrides for the setup hooks.

    Job spans are workflow spans. A contiguous run of workflows that
    use the same setup gets the setup's start hook on its first span
    and the setup's end hook on its last span. Every workflow span
    carries the workflow hooks; spans without any hook map to None so
    they do not fall back to the setup-only defaults.
    """
    starts: dict[str, dict | None] = {}
    ends: dict[str, dict | None] = {}
    if doc is None:
        return starts, ends
    runnable = [
        workflow
        for workflow in doc.enabled_workflows
        if workflow.has_runnable_steps()
    ]
    groups: list[list] = []
    for workflow in runnable:
        if groups and groups[-1][0].setup_uid == workflow.setup_uid:
            groups[-1].append(workflow)
        else:
            groups.append([workflow])
    for group in groups:
        last = group[-1]
        for workflow in group:
            start_macros = [hooks.get(MacroTrigger.WORKFLOW_START)]
            if workflow is group[0]:
                start_macros.insert(0, hooks.get(MacroTrigger.LAYER_START))
            starts[workflow.uid] = _merged_macros(start_macros)

            end_macros = [hooks.get(MacroTrigger.WORKFLOW_END)]
            if workflow is last:
                end_macros.append(hooks.get(MacroTrigger.LAYER_END))
            ends[workflow.uid] = _merged_macros(end_macros)
    return starts, ends


def _build_macro_table(machine: "Machine", doc: "Doc | None") -> dict:
    """Build the MacroTable dict for the Rust encoder."""
    hooks = machine.hookmacros
    macros = machine.macros  # Dict[str, Macro]
    layer_starts, layer_ends = _span_hook_maps(doc, hooks)

    table: dict = {
        "layer_start": _macro_dict(hooks.get(MacroTrigger.LAYER_START)),
        "layer_end": _macro_dict(hooks.get(MacroTrigger.LAYER_END)),
        "layer_start_by_uid": layer_starts,
        "layer_end_by_uid": layer_ends,
        "workpiece_start": _macro_dict(
            hooks.get(MacroTrigger.WORKPIECE_START)
        ),
        "workpiece_end": _macro_dict(hooks.get(MacroTrigger.WORKPIECE_END)),
    }

    # All macros by name for @include resolution
    all_macros: dict[str, dict] = {}
    for name, m in macros.items():
        all_macros[name] = {
            "name": m.name,
            "code": m.code,
            "enabled": m.enabled,
        }
    table["all_macros"] = all_macros

    return table


# ── Laser heads ───────────────────────────────────────────────────


def _build_heads(machine: "Machine") -> list[dict]:
    """Build the encoder heads table for all machine heads.

    Non-laser heads (spindles, knives) are included so their UIDs
    resolve in the encoder (e.g. for tool changes) even though they
    never scale laser power.
    """
    return [
        {
            "uid": head.uid,
            "tool_number": head.tool_number,
            "max_power": float(
                head.max_power if isinstance(head, LaserHead) else 1000.0
            ),
        }
        for head in machine.heads
    ]


# ── Layer WCS ─────────────────────────────────────────────────────


def _build_workflow_wcs(doc: "Doc", machine: "Machine") -> dict[str, str]:
    """Per-workflow WCS command, keyed by workflow UID.

    The encoder matches these against the span markers, whose uid is
    the workflow's; the value is the workflow's layer WCS.
    """
    result: dict[str, str] = {}
    if not doc:
        return result
    for workflow in doc.workflows:
        setup = workflow.setup
        if setup is not None:
            result[workflow.uid] = setup.get_effective_wcs(machine)
    return result


# ── Public entry points ──────────────────────────────────────────


def build_encode_context(ops: Ops, machine: "Machine", doc: "Doc") -> dict:
    """Build the EncodeContext dict for the G-code encoder."""
    path_vars: dict[str, str] = {}
    path_vars.update(_build_machine_path_vars(machine))
    path_vars.update(_build_job_path_vars(ops, doc))

    return {
        "gcode_precision": machine.gcode_precision,
        "max_travel_speed": float(machine.max_travel_speed),
        "unit_scale": machine.unit_system.scale_from_mm,
        "default_head_uid": machine.get_default_head().uid,
        "heads": _build_heads(machine),
        "active_wcs": machine.active_wcs,
        "layer_wcs": _build_workflow_wcs(doc, machine),
        "macros": _build_macro_table(machine, doc),
        "path_vars": path_vars,
        "layer_path_vars": _build_workflow_path_vars_for_doc(doc, machine),
        "workpiece_path_vars": _build_workpiece_path_vars_for_doc(doc),
        "has_z_axis": machine.has_z_axis,
        "power_cap": machine.get_job_power_cap(),
    }


def build_gcode_spec(machine: "Machine", doc: "Doc", ops: Ops) -> GcodeSpec:
    """Build a ``GcodeSpec`` for the machine's configured dialect.

    The context is built from *ops*: for pipeline use the caller
    passes the approximate job ops so path variables such as
    ``job.extents`` are populated; for one-off encodes (framing) the
    ops being encoded are passed directly.
    """
    dialect = machine.dialect
    assert dialect is not None
    return GcodeSpec(
        dialect=dialect_to_spec(dialect, machine),
        context_json=json.dumps(build_encode_context(ops, machine, doc)),
    )


def encode_ops(ops: Ops, spec: Any) -> EncodedOutput:
    """Run a native encoder spec on *ops* and wrap the result."""
    result = ops.encode(Encoder(spec))
    payload = result.payload
    return EncodedOutput(
        text=result.text or "",
        op_map=MachineCodeOpMap(
            op_to_machine_code=result.op_to_machine_code,
            machine_code_to_op=result.machine_code_to_op,
        ),
        driver_data={"payload": bytes(payload)} if payload else {},
    )


def encode_gcode(ops: Ops, machine: "Machine", doc: "Doc") -> EncodedOutput:
    """Encode *ops* with the G-code dialect configured on *machine*."""
    return encode_ops(ops, build_gcode_spec(machine, doc, ops))
