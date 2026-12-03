from __future__ import annotations

from gettext import gettext as _
from typing import TYPE_CHECKING, Any, ClassVar, cast

from raygeo.cnc.execution.specs import ComputePayload, LinkMode
from raygeo.ops.assembly import Assembler
from raygeo.ops.part import Part
from raygeo.ops.state import CoolantMode

from rayforge.core.capability import MachineCapability
from rayforge.core.step import Step
from rayforge.core.varset import (
    IntVar,
    LabeledChoiceVar,
    LengthVar,
    SpeedVar,
    VarSet,
)
from rayforge.machine.models.spindle import SpindleHead

from ..spindle_head_var import SpindleHeadVar

if TYPE_CHECKING:
    from rayforge.context import RayforgeContext
    from rayforge.core.workpiece import WorkPiece
    from rayforge.machine.models.machine import Machine


class CncAssemblerStep(Step):
    """Base class for CNC assembler-driven steps.

    Subclasses set ``ASSEMBLER_NAME`` and override
    ``build_spec`` to construct the matching raygeo spec.
    """

    REQUIRED_MACHINE_CAPS = frozenset({MachineCapability.MILL})
    TYPELABEL = "CNC Step"

    @property
    def show_general_settings(self) -> bool:
        return False

    # Phase 3 turns this on for steps that consume predecessor state.
    uses_global_state: ClassVar[bool] = False

    def __init__(self, name=None, typelabel=None):
        self.tool_diameter: float = 6.0
        self.spindle_rpm: int = 12000
        self.plunge_speed: int = 200
        self.target_depth: float = -5.0
        self.depth_per_pass: float = 1.0
        self.safe_z: float = 2.0
        super().__init__(typelabel=typelabel or self.TYPELABEL, name=name)

    @classmethod
    def create(
        cls,
        context: RayforgeContext,
        name=None,
        **kwargs,
    ) -> CncAssemblerStep:
        machine = context.machine
        step = cls(name=name)
        step.per_workpiece_transformers_dicts = []
        step.per_step_transformers_dicts = []
        if machine is not None:
            default_head = machine.get_default_head()
            step.selected_head_uid = default_head.uid
            step.max_cut_speed = machine.max_cut_speed
            step.max_travel_speed = machine.max_travel_speed
        else:
            step.selected_head_uid = None
        return step

    def set_tool_diameter(self, diameter: float):
        if self.tool_diameter != diameter:
            self.tool_diameter = float(diameter)
            self.updated.send(self)

    def set_spindle_rpm(self, rpm: int):
        if self.spindle_rpm != rpm:
            self.spindle_rpm = int(rpm)
            self.updated.send(self)

    def set_plunge_speed(self, speed: int):
        if self.plunge_speed != speed:
            self.plunge_speed = int(speed)
            self.updated.send(self)

    def set_target_depth(self, depth: float):
        if self.target_depth != depth:
            self.target_depth = float(depth)
            self.updated.send(self)

    def set_depth_per_pass(self, depth: float):
        if self.depth_per_pass != depth:
            self.depth_per_pass = float(depth)
            self.updated.send(self)

    def set_safe_z(self, z: float):
        if self.safe_z != z:
            self.safe_z = float(z)
            self.updated.send(self)

    def aggregate_link_mode(self) -> LinkMode:
        """Retract to the safe height between workpieces.

        A CNC step that cuts into the stock must not travel at depth
        from one workpiece to the next, so the aggregate lifts to this
        step's safe Z after each one. ``uses_global_state`` marks the
        steps that machine a chained operation today; a step that only
        removes material still concatenates directly, as it did before
        this hook existed.
        """
        if not self.uses_global_state:
            return super().aggregate_link_mode()
        return LinkMode.sequential(safe_z=self.safe_z)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "tool_diameter": self.tool_diameter,
                "spindle_rpm": self.spindle_rpm,
                "plunge_speed": self.plunge_speed,
                "target_depth": self.target_depth,
                "depth_per_pass": self.depth_per_pass,
                "safe_z": self.safe_z,
            }
        )
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CncAssemblerStep:
        step = cast("CncAssemblerStep", super().from_dict(data))
        step.tool_diameter = data.get("tool_diameter", step.tool_diameter)
        step.spindle_rpm = data.get("spindle_rpm", step.spindle_rpm)
        step.plunge_speed = data.get("plunge_speed", step.plunge_speed)
        step.target_depth = data.get("target_depth", step.target_depth)
        step.depth_per_pass = data.get("depth_per_pass", step.depth_per_pass)
        step.safe_z = data.get("safe_z", step.safe_z)
        return step

    @classmethod
    def _serialized_keys(cls) -> frozenset[str]:
        return super()._serialized_keys() | frozenset(
            {
                "tool_diameter",
                "spindle_rpm",
                "plunge_speed",
                "target_depth",
                "depth_per_pass",
                "safe_z",
            }
        )

    @classmethod
    def recipe_varset(cls) -> VarSet:
        return VarSet(
            vars=[
                SpindleHeadVar(
                    description=_(
                        "Spindle head used for this step; the machine's "
                        "first spindle is used when unset"
                    )
                ),
                LabeledChoiceVar(
                    key="coolant_method",
                    label=_("Cooling"),
                    choices=[
                        (_("Off"), CoolantMode.OFF.name),
                        (_("Flood"), CoolantMode.FLOOD.name),
                        (_("Mist"), CoolantMode.MIST.name),
                    ],
                    default=CoolantMode.OFF.name,
                    description=_(
                        "Coolant delivered to the workpiece while cutting"
                    ),
                    allow_none=False,
                ),
                IntVar(
                    key="spindle_rpm",
                    label=_("Spindle RPM"),
                    default=12000,
                    min_val=100,
                    max_val=60000,
                ),
                LengthVar(
                    key="tool_diameter",
                    label=_("Tool Diameter"),
                    description=_("Diameter of the cutting tool"),
                    default=6.0,
                    min_val=0.1,
                    max_val=50.0,
                ),
                LengthVar(
                    key="target_depth",
                    label=_("Target Depth"),
                    description=_(
                        "Final depth of the cut (negative is downward)"
                    ),
                    default=-5.0,
                    min_val=-50.0,
                    max_val=0.0,
                ),
                LengthVar(
                    key="depth_per_pass",
                    label=_("Depth per Pass"),
                    description=_("Depth removed by each pass"),
                    default=1.0,
                    min_val=0.1,
                    max_val=10.0,
                ),
                LengthVar(
                    key="safe_z",
                    label=_("Safe Z Height"),
                    description=_("Height to retract between moves"),
                    default=2.0,
                    min_val=0.0,
                    max_val=50.0,
                ),
                *Step.recipe_varset().vars,
                SpeedVar(
                    key="plunge_speed",
                    label=_("Plunge Rate"),
                    description=_("Vertical feed rate"),
                    default=200,
                    min_val=1,
                    role="cut",
                ),
            ]
        )

    @classmethod
    def recipe_varset_groups(cls) -> list[tuple[str, VarSet]]:
        full = cls.recipe_varset()
        base_keys = {v.key for v in CncAssemblerStep.recipe_varset()}
        cnc_vars = [v for v in full if v.key in base_keys]
        step_vars = [v for v in full if v.key not in base_keys]
        cnc_description = _(
            "Spindle head, spindle speed, tool geometry, depth, and "
            "feed rates for this operation."
        )
        cnc_vs = VarSet(vars=cnc_vars, description=cnc_description)
        groups: list[tuple[str, VarSet]] = [(_("CNC"), cnc_vs)]
        if step_vars:
            groups.append((_("Step Settings"), VarSet(vars=step_vars)))
        return groups

    def build_spec(self, workpiece: WorkPiece) -> object:
        """Return the raygeo assembler spec for this step.

        Subclasses must override.
        """
        raise NotImplementedError

    def populate_payload(self, payload, machine: Machine):
        super().populate_payload(payload, machine)
        # The renderer colours ops by power and treats zero as a "no cut"
        # state. Express the spindle's power level as the fraction of its
        # max RPM so a running spindle renders as a cut at the right intensity.
        payload.power = self._spindle_power_fraction(machine)

    def _spindle_power_fraction(self, machine: Machine) -> float:
        """CNC power level in ``[0, 1]`` from the spindle's RPM ratio."""
        head = self.get_selected_head(machine)
        if isinstance(head, SpindleHead):
            return min(1.0, self.spindle_rpm / head.max_rpm)
        return 1.0

    def build_compute_payload(
        self,
        machine: Machine,
        workpiece: WorkPiece,
    ) -> tuple[Part, ComputePayload]:
        part = workpiece.to_part()
        if part is None:
            part = Part(size_mm=workpiece.size)
        spec = self.build_spec(workpiece)
        return part, ComputePayload(
            assembler=Assembler(spec),
            cut_speed=self.cut_speed,
        )

    def assembler_token_params(
        self,
        machine: Machine,
        workpiece: WorkPiece,
    ) -> dict[str, Any]:
        """Return a JSON-serialisable view of ``build_spec``'s params.

        Default implementation reflects the common CNC attributes;
        subclasses extend it with their own.
        """
        return {
            "tool_diameter": self.tool_diameter,
            "target_depth": self.target_depth,
            "depth_per_pass": self.depth_per_pass,
            "safe_z": self.safe_z,
        }
