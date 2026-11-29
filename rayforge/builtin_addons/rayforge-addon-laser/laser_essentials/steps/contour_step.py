from __future__ import annotations

from gettext import gettext as _
from typing import TYPE_CHECKING, Protocol, cast

from raygeo.cnc.execution.specs import ComputePayload
from raygeo.ops.assembly import Assembler
from raygeo.ops.assembly.contour import ContourSelection, ContourSpec
from raygeo.ops.part import Part

from rayforge.core.capability import MachineCapability
from rayforge.core.cut_side import CutOrder, CutSide
from rayforge.core.step import legacy_producer_params
from rayforge.core.step_operates_on import (
    OperatesOnMixin,
    StepOperatesOn,
)
from rayforge.core.varset import (
    BoolVar,
    FlagsVar,
    FloatVar,
    LabeledChoiceVar,
    LengthVar,
    VarSet,
)
from rayforge.pipeline.stage.assembler_helpers import (
    build_part_vector_with_raster_fallback,
)
from rayforge.pipeline.transformer.registry import transformer_registry

from .laser_step import LaserStep

if TYPE_CHECKING:
    from rayforge.context import RayforgeContext
    from rayforge.core.workpiece import WorkPiece
    from rayforge.machine.models.machine import Machine

    class LeadInOutTransformerType(Protocol):
        @staticmethod
        def calculate_auto_distance(
            step_speed: int, max_acceleration: int
        ) -> float: ...


# Raygeo has no explicit NONE flag; intersecting disjoint classes
# yields an empty selection.
_EMPTY_CONTOUR_SELECTION = ContourSelection.OUTERMOST & ContourSelection.NESTED


def _to_raygeo_selection(selection: StepOperatesOn) -> ContourSelection:
    """Map Rayforge's selection flags to raygeo's contour selection."""
    result = _EMPTY_CONTOUR_SELECTION
    if selection & StepOperatesOn.OUTERMOST:
        result = result | ContourSelection.OUTERMOST
    if selection & StepOperatesOn.NESTED:
        result = result | ContourSelection.NESTED
    if selection & StepOperatesOn.OPEN:
        result = result | ContourSelection.OPEN
    return result


class ContourStep(OperatesOnMixin, LaserStep):
    TYPELABEL = _("Contour")
    ICON = "step-contour-symbolic"
    REQUIRED_MACHINE_CAPS = frozenset({MachineCapability.LASER})
    ASSEMBLER_NAME = "contour"

    @classmethod
    def recipe_varset(cls) -> VarSet:
        return VarSet(
            vars=[
                *LaserStep.recipe_varset().vars,
                LabeledChoiceVar(
                    key="cut_side",
                    label=_("Cut Side"),
                    choices=[(cs.label(), cs.name) for cs in CutSide],
                    default="CENTERLINE",
                    allow_none=False,
                ),
                LengthVar(
                    key="offset_mm",
                    label=_("Offset X"),
                    description=_(
                        "Shifts the cut along X per Cut Side. Defaults "
                        "to half the laser spot width"
                    ),
                    default=0.0,
                    sensitive_when=lambda v: v.get("cut_side") != "CENTERLINE",
                ),
                LengthVar(
                    key="offset_y_mm",
                    label=_("Offset Y"),
                    description=_(
                        "Shifts the cut along Y per Cut Side. Defaults "
                        "to half the laser spot height"
                    ),
                    default=0.0,
                    sensitive_when=lambda v: v.get("cut_side") != "CENTERLINE",
                ),
                LabeledChoiceVar(
                    key="cut_order",
                    label=_("Cut Order"),
                    description=_("Processing order for nested paths"),
                    choices=[(co.label(), co.name) for co in CutOrder],
                    default="INSIDE_OUTSIDE",
                    allow_none=False,
                ),
                FlagsVar(
                    key="operates_on",
                    label=_("Operates on"),
                    description=_("Contour classes this step traces"),
                    choices=[
                        (_("Outer contours"), StepOperatesOn.OUTERMOST.value),
                        (_("Inner contours"), StepOperatesOn.NESTED.value),
                        (_("Open paths"), StepOperatesOn.OPEN.value),
                    ],
                    default=StepOperatesOn.ALL.value,
                ),
                LengthVar(
                    key="overcut",
                    label=_("Overcut"),
                    description=_(
                        "Extend closed contours past their start point "
                        "so the cut overlaps itself"
                    ),
                    default=0.0,
                    min_val=0.0,
                    max_val=100.0,
                ),
                BoolVar(
                    key="override_threshold",
                    label=_("Rescan Content"),
                    description=_(
                        "Ignore source geometry and re-trace within "
                        "the workpiece"
                    ),
                    default=False,
                ),
                FloatVar(
                    key="threshold",
                    label=_("Threshold"),
                    description=_(
                        "Brightness level (0.0-1.0) to define edges"
                    ),
                    default=0.5,
                    min_val=0.0,
                    max_val=1.0,
                    visible_when=lambda v: v.get("override_threshold", False),
                ),
            ]
        )

    def __init__(self, name: str | None = None, typelabel: str | None = None):
        super().__init__(typelabel=typelabel or self.TYPELABEL, name=name)
        self.power = 0.8
        self.cut_side = "CENTERLINE"
        self.cut_order = "INSIDE_OUTSIDE"
        self.offset_mm = 0.0
        self.offset_y_mm = 0.0
        self.overcut = 0.0
        self.override_threshold = False
        self.threshold = 0.5

    def get_operation_mode_short(self):
        try:
            return CutSide[self.cut_side].label()
        except (KeyError, TypeError):
            return None

    def get_summary(self) -> str:
        summary = super().get_summary()
        if self.operates_on == StepOperatesOn.ALL:
            return summary
        return _("{summary} · {selection}").format(
            summary=summary, selection=self.operates_on.label()
        )

    def get_cache_params(self) -> dict:
        """Cache params must cover the raster fallback tracing.

        When "Rescan Content" is enabled, the Part is re-traced from
        pixels using the threshold, so either setting changing must
        invalidate the workpiece compute cache even though the
        assembler spec itself is unchanged.
        """
        params = super().get_cache_params()
        params.update(
            {
                "override_threshold": self.override_threshold,
                "threshold": self.threshold,
            }
        )
        return params

    def _signed_offsets(self) -> tuple[float, float]:
        """Return the X/Y offsets after applying the cut-side sign."""
        side = str(self.cut_side).upper()
        if side == CutSide.OUTSIDE.name:
            sign = 1.0
        elif side == CutSide.INSIDE.name:
            sign = -1.0
        else:
            return 0.0, 0.0
        return sign * self.offset_mm, sign * self.offset_y_mm

    def get_assembler_kwargs(
        self,
        machine: Machine,
        workpiece: WorkPiece,
    ) -> dict:
        kwargs: dict = {}
        kwargs["cut_side"] = str(self.cut_side).lower()
        kwargs["cut_order"] = str(self.cut_order).lower()
        kwargs["operates_on"] = int(self.operates_on)
        kwargs["offset_mm"] = self.offset_mm
        kwargs["offset_y_mm"] = self.offset_y_mm
        kwargs["overcut"] = self.overcut
        kwargs["arc_tolerance"] = machine.arc_tolerance
        kwargs["allow_arcs"] = machine.supports_arcs
        kwargs["supports_curves"] = machine.supports_curves
        return kwargs

    def build_compute_payload(
        self,
        machine: Machine,
        workpiece: WorkPiece,
    ) -> tuple[Part, ComputePayload]:
        """Build a :class:`Part` (from the workpiece's vector
        geometry) and a :class:`ComputePayload` carrying a
        :class:`ContourSpec` populated from this step's resolved
        assembler kwargs.

        When the workpiece has no vector boundaries (e.g. an SVG
        with empty ``pristine_geometry``), the source is rendered
        to pixels and traced into geometry before assembling.

        Anisotropic offsets (``offset_mm`` != ``offset_y_mm``) are
        applied to the Part geometry before assembly because the
        assembler spec only carries a single offset distance.
        """
        signed_x, signed_y = self._signed_offsets()
        anisotropic = (
            abs(signed_x - signed_y) > 1e-9
            and abs(signed_x) > 1e-9
            and abs(signed_y) > 1e-9
        )
        part = build_part_vector_with_raster_fallback(
            workpiece,
            self.pixels_per_mm,
            override_threshold=self.override_threshold,
            threshold=self.threshold,
            offset_xy=(signed_x, signed_y) if anisotropic else None,
        )
        kwargs = self.get_assembler_kwargs(machine, workpiece)
        spec = ContourSpec(
            offset_mm=0.0 if anisotropic else kwargs["offset_mm"],
            cut_side=kwargs["cut_side"],
            overcut=kwargs["overcut"],
            cut_order=kwargs["cut_order"],
            operates_on=_to_raygeo_selection(self.operates_on),
            arc_tolerance=kwargs["arc_tolerance"],
            allow_arcs=kwargs["allow_arcs"],
            supports_curves=kwargs["supports_curves"],
        )
        return part, ComputePayload(assembler=Assembler(spec))

    def assembler_token_params(
        self,
        machine: Machine,
        workpiece: WorkPiece,
    ) -> dict | None:
        """Expose the resolved assembler kwargs for the compute token."""
        return self.get_assembler_kwargs(machine, workpiece)

    def apply_import_settings(self, settings: dict) -> None:
        """Apply importer-provided settings this step owns."""
        super().apply_import_settings(settings)
        offset_mm = settings.get("offset_mm")
        if offset_mm is not None:
            self.offset_mm = offset_mm
            if "offset_y_mm" not in settings:
                self.offset_y_mm = offset_mm
        offset_y_mm = settings.get("offset_y_mm")
        if offset_y_mm is not None:
            self.offset_y_mm = offset_y_mm

    def to_dict(self) -> dict:
        data = super().to_dict()
        data["cut_side"] = self.cut_side
        data["cut_order"] = self.cut_order
        data["offset_mm"] = self.offset_mm
        data["offset_y_mm"] = self.offset_y_mm
        data["overcut"] = self.overcut
        data["override_threshold"] = self.override_threshold
        data["threshold"] = self.threshold
        return data

    @classmethod
    def from_dict(cls, data: dict) -> ContourStep:
        step = cast("ContourStep", super().from_dict(data))
        legacy = legacy_producer_params(data)
        step.cut_side = data.get(
            "cut_side",
            legacy.get("cut_side", legacy.get("kerf_mode", "CENTERLINE")),
        )
        step.cut_order = data.get(
            "cut_order", legacy.get("cut_order", "INSIDE_OUTSIDE")
        )
        if "operates_on" not in data:
            remove_inner = data.get(
                "remove_inner_paths", legacy.get("remove_inner_paths", False)
            )
            step.operates_on = (
                StepOperatesOn.OUTERMOST | StepOperatesOn.OPEN
                if remove_inner
                else StepOperatesOn.ALL
            )
        if "offset_mm" in data:
            step.offset_mm = data["offset_mm"]
        else:
            path_offset = data.get(
                "path_offset_mm",
                legacy.get("path_offset_mm", legacy.get("offset_mm", 0.0)),
            )
            step.offset_mm = path_offset + (data.get("kerf_mm", 0.0) / 2.0)
        step.offset_y_mm = data.get("offset_y_mm", step.offset_mm)
        step.overcut = data.get("overcut", legacy.get("overcut", 0.0))
        step.override_threshold = data.get(
            "override_threshold",
            legacy.get("override_threshold", False),
        )
        step.threshold = data.get("threshold", legacy.get("threshold", 0.5))
        return step

    @classmethod
    def _serialized_keys(cls) -> frozenset[str]:
        return super()._serialized_keys() | frozenset(
            {
                "cut_side",
                "cut_order",
                "remove_inner_paths",
                "offset_mm",
                "offset_y_mm",
                "overcut",
                "override_threshold",
                "threshold",
            }
        )

    @classmethod
    def get_default_transformers_dicts(cls) -> tuple[list, list]:
        Smooth = transformer_registry.get("Smooth")
        LeadInOutTransformer = transformer_registry.get("LeadInOutTransformer")
        TabOpsTransformer = transformer_registry.get("TabOpsTransformer")
        PerforationTransformer = transformer_registry.get(
            "PerforationTransformer"
        )
        CropTransformer = transformer_registry.get("CropTransformer")
        MergeLinesTransformer = transformer_registry.get(
            "MergeLinesTransformer"
        )
        Optimize = transformer_registry.get("Optimize")
        MultiPassTransformer = transformer_registry.get("MultiPassTransformer")
        assert Smooth is not None
        assert LeadInOutTransformer is not None
        assert TabOpsTransformer is not None
        assert PerforationTransformer is not None
        assert CropTransformer is not None
        assert MergeLinesTransformer is not None
        assert Optimize is not None
        assert MultiPassTransformer is not None
        optimize_dict = Optimize().to_dict()
        return [
            Smooth(enabled=False, amount=20).to_dict(),
            LeadInOutTransformer(
                enabled=False, lead_in_mm=0, lead_out_mm=0, auto=True
            ).to_dict(),
            TabOpsTransformer().to_dict(),
            PerforationTransformer(enabled=False).to_dict(),
            CropTransformer(enabled=False).to_dict(),
            optimize_dict,
        ], [
            MergeLinesTransformer().to_dict(),
            optimize_dict,
            MultiPassTransformer(passes=1, z_step_down=0.0).to_dict(),
        ]

    @classmethod
    def create(
        cls,
        context: RayforgeContext,
        name: str | None = None,
        optimize: bool = True,
        **kwargs,
    ) -> ContourStep:
        machine = context.machine
        assert machine is not None
        default_head = machine.get_default_laser_head()
        if default_head is None:
            raise ValueError("Machine has no laser heads configured.")

        step = cls(name=name)
        per_wp, per_step = cls.get_default_transformers_dicts()
        if not optimize:
            per_wp = [t for t in per_wp if t.get("name") != "Optimize"]

        step.per_workpiece_transformers_dicts = per_wp
        step.per_step_transformers_dicts = per_step
        step.selected_head_uid = default_head.uid
        step.offset_mm, step.offset_y_mm = default_head.kerf_xy_mm
        step.max_cut_speed = machine.max_cut_speed
        step.max_travel_speed = machine.max_travel_speed
        # Operating feed defaults are machine-derived: the machine only
        # exposes its ceiling, so the default is that ceiling, bounded by
        # the operation's typical feed rate.
        step.cut_speed = min(machine.max_cut_speed, 500)
        params = machine.get_pwm_params(default_head)
        if params is not None:
            step.frequency = params.frequency
            step.pulse_width = params.pulse_width

        LeadInOutTransformer = cast(
            "LeadInOutTransformerType",
            transformer_registry.get("LeadInOutTransformer"),
        )
        if LeadInOutTransformer:
            calc = LeadInOutTransformer.calculate_auto_distance
            auto_distance = calc(step.cut_speed, machine.acceleration)
            for t in per_wp:
                if t.get("name") == "LeadInOutTransformer":
                    t["lead_in_mm"] = auto_distance
                    t["lead_out_mm"] = auto_distance

        return step
