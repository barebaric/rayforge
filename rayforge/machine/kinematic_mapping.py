from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from raygeo.ops import Ops
from raygeo.ops.axis import Axis

from ..core.setup import Setup
from ..core.workflow import Workflow
from .kinematic_math import KinematicMath
from .models.rotary_module import RotaryMode, RotaryType

if TYPE_CHECKING:
    from ..core.doc import Doc
    from .assembly import Assembly
    from .models.machine import Machine
    from .models.rotary_module import RotaryModule


def _resolve_rotary_setup_by_uid(marker_uid: str, doc):
    """Return the Setup if it has rotary enabled.

    The span markers carry the workflow uid; the workflow's setup
    decides whether rotary mapping applies. A bare setup uid is
    accepted too (e.g. hand-built ops in tests).
    """
    descendant = doc.find_descendant_by_uid(marker_uid)
    if isinstance(descendant, Setup):
        setup = descendant
    elif isinstance(descendant, Workflow):
        setup = descendant.setup
    else:
        return None
    if setup is None or not setup.rotary_enabled:
        return None
    return setup


def _is_valid_replacement_module(module):
    """Check whether an AXIS_REPLACEMENT module is valid for mapping.

    Modules in AXIS_REPLACEMENT mode are only valid when they have a
    positive ``mm_per_rotation`` *or* their target axis is one of the
    standard XYZ axes (which can accept degree values directly).
    """
    if not module.is_replacement():
        return True
    if module.mm_per_rotation > 0:
        return True
    return module.axis in KinematicMapping._AXIS_TO_INDEX


@dataclass(frozen=True)
class RotaryAxisConfig:
    """Resolved rotary configuration for a setup.

    ``source_axis`` is the world-space axis whose movement is mapped
    onto ``rotary_axis``. ``module`` is the effective rotary module
    resolved for the setup (``None`` when rotary is disabled or no
    module applies).
    """

    source_axis: Axis
    rotary_axis: Axis | None
    module: RotaryModule | None = None


def resolve_setup_rotary(
    setup: Setup | None, machine: Machine
) -> RotaryAxisConfig:
    """Resolve the rotary axis configuration for *setup*.

    Single source of truth shared by ``OpPlayer``, ``SnapshotBuilder``,
    and the 3D canvas.  Rotary is only active for setups with
    ``rotary_enabled``; the effective module is resolved through
    ``machine.get_rotary_module_for_setup`` (including default-module
    fallback).  TRUE_4TH_AXIS modules map the source axis onto
    ``module.axis``; all other modes use ``Axis.Y`` as the rotary axis.
    """
    if not isinstance(setup, Setup) or not setup.rotary_enabled:
        return RotaryAxisConfig(Axis.Y, None, None)
    module = machine.get_rotary_module_for_setup(setup)
    if module is None:
        return RotaryAxisConfig(Axis.Y, None, None)
    if module.mode == RotaryMode.TRUE_4TH_AXIS:
        rotary_axis = module.axis
    else:
        rotary_axis = Axis.Y
    return RotaryAxisConfig(Axis.Y, rotary_axis, module)


def build_setup_assembly(
    machine: Machine,
    setup: Setup | None = None,
) -> Assembly:
    """Build a throwaway assembly for *setup*'s rotary config.

    Reads only: it resolves the setup's rotary module via
    ``machine.get_rotary_module_for_setup`` and builds a fresh assembly
    without mutating the machine.  When *setup* is None or flat, a flat
    assembly (no rotary) is returned.
    """
    modules = None
    if setup is not None and setup.rotary_enabled:
        module = machine.get_rotary_module_for_setup(setup)
        if module is not None:
            modules = {module.uid: module}
    return machine.build_assembly_for_rotary(modules)


class KinematicMapping:
    """Applies rotary kinematic mapping to world-space ops.

    Converts Y-axis mu values to degrees and stores them in
    extra_axes.  The source axis is always Y.

    Operates on world-space ops, before the world→machine transform.
    """

    def __init__(
        self,
        rotary_axis: Axis,
        diameter: float,
        gear_ratio: float = 1.0,
        reverse: bool = False,
        axis_position: float = 0.0,
        axis_position_3d: np.ndarray | None = None,
        cylinder_dir: np.ndarray | None = None,
        replaced_axis: Axis | None = None,
    ):
        self.rotary_axis = rotary_axis
        self.diameter = diameter
        self.gear_ratio = gear_ratio
        self.reverse = reverse
        self.replaced_axis = replaced_axis
        self.axis_position = axis_position
        if axis_position_3d is not None:
            self.axis_position_3d = axis_position_3d.astype(np.float64)
        else:
            v = np.zeros(3, dtype=np.float64)
            v[1] = axis_position
            self.axis_position_3d = v
        if cylinder_dir is not None:
            self.cylinder_dir = cylinder_dir.astype(np.float64)
        else:
            self.cylinder_dir = np.array([1.0, 0.0, 0.0])

    @classmethod
    def from_rotary_module(
        cls,
        module: RotaryModule,
        diameter: float,
        apply_gear_ratio: bool = True,
    ) -> KinematicMapping | None:
        if module.mode == RotaryMode.TRUE_4TH_AXIS:
            rotary_axis = module.axis
            replaced_axis = None
        else:
            rotary_axis = Axis.Y
            replaced_axis = module.axis

        if apply_gear_ratio:
            ratio = KinematicMath.gear_ratio(
                module.rotary_type == RotaryType.ROLLERS,
                diameter,
                module.roller_diameter,
            )
        else:
            ratio = 1.0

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

        axis_position = float(axis_position_3d[1])

        return cls(
            rotary_axis=rotary_axis,
            diameter=diameter,
            gear_ratio=ratio,
            reverse=module.reverse_axis,
            axis_position=axis_position,
            axis_position_3d=axis_position_3d,
            cylinder_dir=cylinder_dir,
            replaced_axis=replaced_axis,
        )

    def _mm_to_degrees(self, mm: float) -> float:
        return KinematicMath.mm_to_degrees(
            mm,
            self.diameter,
            gear_ratio=self.gear_ratio,
            reverse=self.reverse,
        )

    _AXIS_TO_INDEX: ClassVar[dict[Axis, int]] = {
        Axis.X: 0,
        Axis.Y: 1,
        Axis.Z: 2,
    }

    def apply(self, ops: Ops) -> None:
        replaced_idx = (
            self._AXIS_TO_INDEX.get(self.replaced_axis)
            if self.replaced_axis is not None
            else None
        )

        def on_endpoint(
            end: list[float],
            extra_axes: dict[Axis, float],
        ) -> None:
            degrees = self._mm_to_degrees(end[1])
            extra_axes[self.rotary_axis] = degrees
            end[1] = float(
                self.axis_position_3d[1] + end[0] * self.cylinder_dir[1]
            )
            if replaced_idx is not None:
                end[replaced_idx] = 0.0

        def on_aux_point(point: list[float]) -> None:
            point[1] = self._mm_to_degrees(point[1])

        ops.transform_moving(on_endpoint, on_aux_point)

    @staticmethod
    def apply_to_job_ops(
        ops: Ops,
        doc: Doc,
        machine: Machine,
        apply_scaled_mu: bool = False,
        apply_gear_ratio: bool = True,
    ) -> None:
        """Apply per-setup rotary axis mapping to a full job's ops.

        Walks the command stream looking for ``LayerStartCommand``
        markers (whose uid is the workflow's).  For each marker whose
        setup has rotary enabled, resolves the setup's ``RotaryModule``
        and applies a ``KinematicMapping`` (Y→degrees) to that span's
        movement commands in-place.

        This is the single entry point for both the UI path (3D canvas /
        OpPlayer via ``job_compute.py``) and the G-code encoding path
        (via ``Machine.encode_ops()``).

        Args:
            ops: Assembled ops in world-space coordinates.  Modified
                in-place.
            doc: The document that owns the setups (used to look up
                per-setup rotary configuration).
            machine: The machine whose ``rotary_modules`` dict is used
                to resolve module UIDs.
            apply_scaled_mu: When *True*, also convert degrees to
                scaled machine units for ``AXIS_REPLACEMENT`` layers.
                The G-code path passes ``False`` and defers this step
                until *after* the world→machine coordinate transform
                (see ``Machine._apply_replacement_downstream()``).
                The UI path passes ``False`` because the 3D canvas
                works in world-space degrees.
            apply_gear_ratio: When *True*, the roller gear ratio is
                included in the degrees-to-mu conversion.  Pass
                ``False`` for visualisation paths that should represent
                the object geometry directly, without the roller
                encoding.
        """

        if not machine.rotary_modules or not doc.has_rotary_setup:
            return

        def _on_setup(marker_uid: str, span_ops: Ops) -> None:
            setup = _resolve_rotary_setup_by_uid(marker_uid, doc)
            if setup is None:
                return
            module = machine.get_rotary_module_for_setup(setup)
            if module is None or not _is_valid_replacement_module(module):
                return
            mapping = KinematicMapping.from_rotary_module(
                module,
                setup.rotary_diameter,
                apply_gear_ratio=apply_gear_ratio,
            )
            if mapping is None:
                return
            mapping.apply(span_ops)
            if apply_scaled_mu and module.mode == RotaryMode.AXIS_REPLACEMENT:
                KinematicMapping.degrees_to_mm_pass(
                    span_ops,
                    module.mm_per_rotation,
                    target_axis=module.axis,
                )

        ops.transform_layers(_on_setup)

    @staticmethod
    def degrees_to_mm_pass(
        ops: Ops,
        mm_per_rotation: float,
        target_axis: Axis = Axis.Y,
    ) -> None:
        idx = KinematicMapping._AXIS_TO_INDEX.get(target_axis, 1)
        null_source = (
            target_axis != Axis.Y
            and target_axis in KinematicMapping._AXIS_TO_INDEX
        )

        def on_endpoint(
            end: list[float],
            extra_axes: dict[Axis, float],
        ) -> None:
            degrees = extra_axes.pop(Axis.Y, None)
            if degrees is None:
                return
            end[idx] = KinematicMath.degrees_to_mm(degrees, mm_per_rotation)
            if null_source:
                end[1] = 0.0

        def on_aux_point(point: list[float]) -> None:
            if idx < len(point):
                point[idx] = KinematicMath.degrees_to_mm(
                    point[idx], mm_per_rotation
                )
            if null_source:
                point[1] = 0.0

        ops.transform_moving(on_endpoint, on_aux_point)
