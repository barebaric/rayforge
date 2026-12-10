"""Machine-transform stage builder for the intent pipeline."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from raygeo.cnc.execution.specs import (
    MachineTransformSpec,
    RotaryMappingSpec,
)

from ...machine.kinematic_math import KinematicMath
from ...machine.models.coordspace import MachineSpace
from ...machine.models.rotary_module import RotaryMode, RotaryType
from .context import BuildContextMixin, canonical, hash_int
from .keys import job_key, job_machinexform_key

if TYPE_CHECKING:
    from raygeo.pipeline.request import NodeRequest

    from ...core.doc import Doc
    from ...machine.models.machine import Machine
    from .compute import StepRun

logger = logging.getLogger(__name__)


def machine_token_payload(machine: Machine | None, doc: Doc) -> Any:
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
        # Encoder-specific setup (e.g. raster resolution) lives in the
        # driver args, so a change there must invalidate the encode.
        "driver_args": canonical(machine.driver_args),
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


def merge_post_processor_dicts(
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


def machine_transform_config_payload(
    machine: Machine, doc: Doc
) -> dict[str, Any]:
    """Build a JSON-serialisable payload of machine transform config
    for the machine-transform token."""

    payload: dict[str, Any] = {
        "wcs_origin_is_workarea_origin": machine.wcs_origin_is_workarea_origin,
        "active_wcs_offset": list(machine.get_active_wcs_offset()),
        "default_post_processors_dicts": canonical(
            machine.default_post_processors_dicts
        ),
    }
    if machine.bed_mesh is not None:
        mesh = machine.bed_mesh
        payload["bed_mesh"] = canonical(
            {
                "uid": mesh.uid,
                "heights": mesh.heights,
                "nx": mesh.nx,
                "ny": mesh.ny,
            }
        )
    for workflow in doc.workflows:
        if workflow.post_processors_dicts:
            payload[f"post_processors:{workflow.uid}"] = canonical(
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


class MachineTransformStageMixin(BuildContextMixin):
    """Builds the machine-transform node and its config/token."""

    if TYPE_CHECKING:

        def _job_token(
            self, doc: Doc, runs: list[tuple[StepRun, int]]
        ) -> int: ...

    def _build_machine_transform_node(
        self,
        doc: Doc,
        out: list[NodeRequest],
        runs: list[tuple[StepRun, int]],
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
        token = self._machine_transform_token(doc, runs)
        stage = self._build_machine_transform_stage(doc)
        # The machine-space ops are consumed solely by the encoder
        # during the same run, so they are not cached: caching would
        # retain a full extra copy of the job's command buffer between
        # builds.
        out.append(self._make_request(key, token, stage, cacheable=False))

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
        merged = merge_post_processor_dicts(fallback or [], transformer_dicts)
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

    def _machine_transform_token(
        self, doc: Doc, runs: list[tuple[StepRun, int]]
    ) -> int:
        """Compute the version token for the machine-transform node.

        Folds in the job aggregate's token plus the machine identity
        (supports_curves, reverse_z, WCS config, rotary module config)
        so any change to the machine or job invalidates the cache.
        """
        payload = {
            "kind": "machine_transform",
            "job_token": self._job_token(doc, runs),
            "machine": machine_token_payload(self._machine, doc),
        }
        if self._machine is not None:
            cfg = machine_transform_config_payload(self._machine, doc)
            payload.update(cfg)
        return hash_int(payload)
