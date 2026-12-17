import logging
import uuid
from collections.abc import Iterable, Sequence
from gettext import gettext as _
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Optional,
    cast,
)

from blinker import Signal
from raygeo.cnc.execution.specs import ComputePayload, LinkMode
from raygeo.ops import Ops
from raygeo.ops.assembly import Assembler
from raygeo.ops.assembly.contour import ContourSpec
from raygeo.ops.part import Part
from raygeo.ops.state import CoolantMode

from ..machine.models.head import Head
from ..machine.models.laser import LaserHead
from ..machine.models.spindle import SpindleHead
from ..pipeline.transformer.registry import transformer_registry
from ..shared.units.formatter import format_value
from .capability import MachineCapability
from .color import normalize_color
from .group import Group
from .image_edit import ImageEditStep
from .item import DocItem, VisibleMixin
from .step_registry import step_registry
from .step_target import StepTarget, merge_targets
from .varset import SpeedVar, VarSet
from .workpiece import WorkPiece

if TYPE_CHECKING:
    from ..context import RayforgeContext
    from ..machine.models.machine import Machine
    from .setup import Setup
    from .workflow import Workflow


logger = logging.getLogger(__name__)

_COOLANT_MODE_BY_NAME = {
    mode.name: mode
    for mode in (CoolantMode.OFF, CoolantMode.FLOOD, CoolantMode.MIST)
}


def legacy_producer_params(data: dict[str, Any]) -> dict[str, Any]:
    """Return the legacy ``opsproducer_dict.params`` payload, if any.

    Projects saved before the raygeo-pipeline refactor stored each
    step's producer configuration under ``opsproducer_dict``.  Step
    ``from_dict`` implementations consult this payload so the saved
    parameters survive loading; current-format top-level keys always
    take precedence.
    """
    opsproducer = data.get("opsproducer_dict")
    if isinstance(opsproducer, dict):
        params = opsproducer.get("params")
        if isinstance(params, dict):
            return params
    return {}


class Step(DocItem, VisibleMixin):
    """
    An OpsProducer configuration that operates on WorkPieces.

    A Step is a stateless configuration object that defines a single
    operation (e.g., outline, engrave) to be performed. It holds its
    configuration as serializable dictionaries.
    """

    HIDDEN: bool = False
    ICON: str = ""
    REQUIRED_MACHINE_CAPS: ClassVar[frozenset[MachineCapability]] = frozenset()
    TYPELABEL: ClassVar[str] = ""
    ASSEMBLER_NAME: ClassVar[str] = ""
    uses_global_state: ClassVar[bool] = False

    #: Whether this step kind operates on workpieces.
    #: Geometry-less steps (e.g. the Command step) run once at their
    #: workflow position instead of once per workpiece; the intent
    #: builder gives them a single compute node with no workpiece
    #: markers.
    needs_workpieces: ClassVar[bool] = True

    def __init__(
        self,
        typelabel: str,
        name: str | None = None,
    ):
        super().__init__(name=name or typelabel)
        self.typelabel = typelabel
        self.selected_head_uid: str | None = None
        #: The color of this step's toolpath, or None to use the
        #: workflow's. A step-level color exists so one operation can be
        #: told apart from its siblings in the same workflow.
        self.color: str | None = None
        #: The targets this step operates on, in its own order. Each
        #: entry names a part or group and may limit the work to the
        #: geometry from certain source layers.
        self.targets: list[StepTarget] = []
        self.applied_recipe_uid: str | None = None

        per_wp_defaults, per_sp_defaults = (
            self.get_default_transformers_dicts()
        )
        self.per_workpiece_transformers_dicts: list[dict[str, Any]] = list(
            per_wp_defaults
        )
        self.per_step_transformers_dicts: list[dict[str, Any]] = list(
            per_sp_defaults
        )

        self.pixels_per_mm = 50, 50

        # Whether this step contributes to the generated job. Hiding a
        # step (``visible``) only removes it from the canvas and the 3D
        # preview; disabling it is what removes its work from the
        # G-code. The two are deliberately separate so a user can
        # inspect a toolpath without emitting it.
        self.enabled: bool = True

        # Signals for notifying of model changes. visibility_changed
        # is provided by the @visible decorator.
        self.per_step_transformer_changed = Signal()

        # Default machine-dependent values.
        self.cut_speed: int = 500
        self.max_cut_speed = 10000
        self.travel_speed: int = 5000
        self.max_travel_speed = 10000

        # Coolant method used while this step runs.
        self.coolant_method: CoolantMode = CoolantMode.OFF

        # Forward compatibility: store unknown attributes
        self.extra: dict[str, Any] = {}

        # Set when a step of an unknown type is deserialized, so the
        # original type name can be reported and round-tripped.
        self._original_step_type: str | None = None

    @classmethod
    def recipe_varset(cls) -> VarSet:
        """The VarSet used to render this step type's recipe editor.

        The base returns the shared motion vars. Domain bases and
        concrete steps extend this (via ``super()`` composition) with
        their own attributes. Recipe extraction keys are derived from
        this varset via :meth:`recipe_keys`, so the editor and the
        extractor agree.
        """
        return VarSet(
            vars=[
                SpeedVar(
                    key="cut_speed",
                    label=_("Cut Speed"),
                    description=_("Speed of the cutting operation"),
                    default=500,
                    min_val=1,
                    role="cut",
                ),
                SpeedVar(
                    key="travel_speed",
                    label=_("Travel Speed"),
                    description=_("Speed of rapid positioning moves"),
                    default=5000,
                    min_val=1,
                    role="travel",
                ),
            ]
        )

    @classmethod
    def recipe_keys(cls) -> tuple[str, ...]:
        """The step attribute keys eligible for recipe extraction.

        Derived from :meth:`recipe_varset` so the editor and the
        extractor always agree on which attributes a step's recipe
        carries. Domain bases and concrete steps inherit this through
        the same ``super()`` composition as :meth:`recipe_varset`.
        """
        return tuple(var.key for var in cls.recipe_varset())

    @classmethod
    def recipe_value(cls, key: str, value: Any) -> Any:
        """Serialize a step attribute value for recipe storage and
        comparison.

        The base serializes enum-backed attributes (e.g.
        ``coolant_method``) to their string names so recipes stay
        YAML-safe. Other values pass through unchanged. Domain bases
        extend this via ``super()`` composition.
        """
        if key == "coolant_method" and isinstance(value, CoolantMode):
            return value.name
        return value

    def get_recipe_setter_name(self, key: str) -> str | None:
        """The ``set_{key}`` setter name for a recipe key, if any.

        Only keys the step type owns via :meth:`recipe_keys` are
        considered; any other key yields ``None``. Callers use this to
        apply a recipe setting through the step's own setter (which
        keeps invariants and emits update signals) instead of raw
        attribute assignment.
        """
        if key not in self.recipe_keys():
            return None
        name = f"set_{key}"
        return name if hasattr(type(self), name) else None

    def set_recipe_value(self, key: str, value: Any) -> None:
        """Apply a recipe value to this step.

        Only keys the step type owns via :meth:`recipe_keys` are
        applied; anything else is ignored. Recipe files are
        user-provided, so this must never reach arbitrary step
        attributes. Prefers the ``set_{key}`` setter when this step
        type provides one, falling back to plain attribute assignment.
        Domain bases override this to deserialize stored values (e.g.
        enum names) before applying them.
        """
        if key not in self.recipe_keys():
            return
        setter_name = self.get_recipe_setter_name(key)
        if setter_name is not None:
            getattr(self, setter_name)(value)
        else:
            setattr(self, key, value)

    @classmethod
    def recipe_varset_groups(cls) -> list[tuple[str, VarSet]]:
        """Split :meth:`recipe_varset` into named groups for the editor.

        Returns a list of ``(title, varset)`` pairs. The base returns a
        single group. Domain bases override this to separate inherited
        process settings from step-specific settings (e.g. "Laser" vs
        "Step Settings").
        """
        return [(_("Settings"), cls.recipe_varset())]

    @classmethod
    def common_recipe_varset_groups(
        cls, step_classes: list[type["Step"]]
    ) -> list[tuple[str, VarSet]]:
        """Settings groups common to all the given step types.

        Used by the recipe editor when a recipe targets more than one
        step type: only settings shared by every selected type are
        offered. The group structure (titles) of the lowest common
        ancestor of the selected types is reused, with each group
        filtered down to the keys present in every type's
        :meth:`recipe_varset`. Mixing laser and CNC steps therefore
        yields the base "Settings" group rather than a domain tab.
        Falls back to the base :meth:`recipe_varset_groups` when
        nothing is shared.
        """
        if not step_classes:
            return cls.recipe_varset_groups()

        common_keys: set[str] | None = None
        for step_cls in step_classes:
            keys = {var.key for var in step_cls.recipe_varset()}
            common_keys = keys if common_keys is None else common_keys & keys
            if not common_keys:
                break

        if not common_keys:
            return cls.recipe_varset_groups()

        reference = cls._common_base(step_classes)
        groups: list[tuple[str, VarSet]] = []
        for title, varset in reference.recipe_varset_groups():
            filtered = [v for v in varset if v.key in common_keys]
            if filtered:
                groups.append(
                    (
                        title,
                        VarSet(vars=filtered, description=varset.description),
                    )
                )
        return groups or cls.recipe_varset_groups()

    @staticmethod
    def _common_base(
        step_classes: list[type["Step"]],
    ) -> type["Step"]:
        """The most-derived step class that all given classes inherit.

        Walks the first class's MRO and returns the first candidate
        that every given class is a subclass of. This is the class
        whose :meth:`recipe_varset_groups` structure applies to the
        whole selection (e.g. ``Step`` for a laser + CNC mix, so the
        editor shows the neutral "Settings" group instead of a domain
        tab).
        """
        for candidate in step_classes[0].__mro__:
            if all(issubclass(cls, candidate) for cls in step_classes):
                return candidate
        return Step

    @classmethod
    def common_transformer_dicts(
        cls, step_classes: list[type["Step"]]
    ) -> list[dict[str, Any]]:
        """Transformer dicts common to all the given step types.

        Analogous to :meth:`common_recipe_varset_groups`: when a recipe
        targets more than one step type, only transformers present in
        every type's :meth:`get_default_transformers_dicts` are
        offered. Returns a deduplicated list of copies using the first
        type's dicts as the structural reference. Empty when no classes
        are given.
        """
        if not step_classes:
            return []

        common_names: set[str] | None = None
        for step_cls in step_classes:
            per_wp, per_step = step_cls.get_default_transformers_dicts()
            names = {
                d.get("name")
                for d in list(per_wp) + list(per_step)
                if d.get("name")
            }
            common_names = (
                names if common_names is None else common_names & names
            )
            if not common_names:
                break

        if not common_names:
            return []

        reference_wp, reference_step = step_classes[
            0
        ].get_default_transformers_dicts()
        result: list[dict[str, Any]] = []
        for t_dict in list(reference_wp) + list(reference_step):
            name = t_dict.get("name")
            if not name or name not in common_names:
                continue
            if any(d.get("name") == name for d in result):
                continue
            result.append(dict(t_dict))
        return result

    @staticmethod
    def _dedupe_transformer_dicts_by_name(
        dicts: list[dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        """Return a ``name -> dict`` map, keeping the first occurrence.

        Used to deduplicate a step's combined per-workpiece + per-step
        transformer dicts (a single dict can appear in both lists and is
        shared by reference).
        """
        out: dict[str, dict[str, Any]] = {}
        for t_dict in dicts:
            name = t_dict.get("name")
            if name and name not in out:
                out[name] = t_dict
        return out

    @classmethod
    def create(
        cls,
        context: "RayforgeContext",
        name: str | None = None,
        **kwargs,
    ) -> "Step":
        """
        Factory method to create a fully configured step instance.

        Subclasses must override this to provide default configuration
        based on the context (e.g., machine settings).
        """
        raise NotImplementedError(
            f"{cls.__name__}.create() must be implemented by subclass"
        )

    def get_assembler_kwargs(
        self,
        machine: "Machine",
        workpiece: "WorkPiece",
    ) -> dict[str, Any]:
        """Build the kwargs dict for :meth:`~.AssemblerRegistry.assemble`."""
        return {}

    def build_compute_payload(
        self,
        machine: "Machine",
        workpiece: "WorkPiece",
    ) -> "tuple[Part, ComputePayload]":
        """
        Build the raygeo :class:`Part` and :class:`ComputePayload` for
        a workpiece compute node of the new intent pipeline.

        The base implementation returns a default payload wrapping a
        bare :class:`ContourSpec` assembler and a :class:`Part`
        built from the workpiece's vector geometry (or an empty
        :class:`Part` when the workpiece has no boundaries).  Step
        kinds with a real raygeo assembler override this to populate
        the assembler spec from their own machine resolution (see
        :class:`ContourStep`, :class:`EngraveStep`).

        :param machine: The machine context the step resolves its
            process defaults from.
        :param workpiece: The workpiece this compute node runs against.
        :returns: ``(part, payload)`` for ``StageSpec.Compute``.
        """
        part = workpiece.to_part()
        if part is None:
            part = Part(size_mm=workpiece.size)
        return part, ComputePayload(assembler=Assembler(ContourSpec()))

    def build_command_payload(
        self,
        machine: "Machine",
    ) -> "tuple[Part, ComputePayload]":
        """
        Build the raygeo :class:`Part` and :class:`ComputePayload`
        for the single compute node of a geometry-less step
        (``needs_workpieces == False``).

        Such steps run once at their workflow position and have no
        workpiece context; the default returns an empty part
        and a bare :class:`ContourSpec` payload. Geometry-less step
        kinds override this with their own assembler (see
        :class:`CommandStep`).

        :param machine: The machine context the step resolves its
            process defaults from.
        :returns: ``(part, payload)`` for ``StageSpec.Compute``.
        """
        return (
            Part(size_mm=(0.0, 0.0)),
            ComputePayload(assembler=Assembler(ContourSpec())),
        )

    def assembler_token_params(
        self,
        machine: "Machine",
        workpiece: "WorkPiece",
    ) -> dict[str, Any] | None:
        """
        Return a JSON-serialisable dict of the assembler spec
        parameters that this step resolves for *machine*.

        The value is folded into the workpiece compute token so that
        changes to step-specific assembler inputs (e.g. ``cut_side``
        for ContourStep) invalidate the cache even when the generic
        step parameters are unchanged.

        The base implementation returns :data:`None`, leaving the
        compute token unaffected.  Step kinds that wire a real
        assembler spec override this (see :class:`ContourStep`).
        """
        return None

    def populate_payload(self, payload, machine: "Machine"):
        """Set domain-specific fields on the ComputePayload.

        The base stamps the shared motion fields and the resolved head
        uid, leaving the process power at its neutral default. Domain
        bases override this to add their own process fields (e.g. laser
        power) and never read attributes they do not own.
        """
        payload.cut_speed = self.cut_speed
        head = self.get_selected_head(machine)
        payload.head_uid = head.uid if head else None
        payload.power = 0.0
        self._populate_laser_physics(payload, head)

    @staticmethod
    def _populate_laser_physics(payload, head) -> None:
        """Stamp the laser physics fields the burn fluence model needs.

        Reads wavelength, optical wattage, spot size, and scan speed
        from the selected head when it is a ``LaserHead``. The cut
        speed is the step's ``cut_speed`` (mm/min → mm/s). Unconfigured
        heads leave the 0-sentinels; the raygeo converter falls back
        to neutral defaults so the burn still renders.
        """
        if not isinstance(head, LaserHead):
            return
        payload.wavelength_nm = head.effective_wavelength_nm()
        payload.max_power_watts = head.effective_max_power_watts()
        spot_x, spot_y = LaserHead.get_spot_size(head)
        payload.spot_size_mm = (spot_x, spot_y)
        # cut_speed is mm/min; the fluence model wants mm/s.
        payload.scan_speed_mm_per_s = max(0.0, payload.cut_speed / 60.0)
        if payload.scan_speed_mm_per_s <= 0.0:
            # Fallback so a zero cut speed does not zero the fluence.
            payload.scan_speed_mm_per_s = 100.0

    def get_laser_cache_params(self, machine) -> dict[str, Any]:
        """JSON-serialisable effective laser physics for cache tokens.

        The burn fluence model consumes the selected head's wavelength,
        optical wattage, and spot size (plus this step's cut speed via
        the scan-speed conversion). Folding them into the compute token
        ensures a machine-power/wavelength/spot change invalidates the
        raster/vector compute cache — otherwise the pipeline would keep
        returning the pre-change burn until some unrelated edit bumps
        the token. Returns ``{}`` for non-laser or headless steps.
        """
        head = self.get_selected_head(machine)
        if not isinstance(head, LaserHead):
            return {}
        spot_x, spot_y = LaserHead.get_spot_size(head)
        return {
            "wavelength_nm": head.effective_wavelength_nm(),
            "max_power_watts": head.effective_max_power_watts(),
            "spot_size_mm": [spot_x, spot_y],
            "cut_speed_mm_min": self.cut_speed,
        }

    def get_cache_params(self) -> dict[str, Any]:
        """JSON-serialisable step attributes that influence compute output.

        UIDs and cosmetic fields are intentionally omitted so the token
        only changes when the actual compute inputs change. Domain bases
        extend this with their own process attributes.
        """
        return {
            "type": type(self).__name__,
            "visible": self.visible,
            "cut_speed": self.cut_speed,
            "max_cut_speed": self.max_cut_speed,
            "travel_speed": self.travel_speed,
            "max_travel_speed": self.max_travel_speed,
            "coolant_method": self.coolant_method.name,
            "pixels_per_mm": list(self.pixels_per_mm),
        }

    def transformer_settings(self) -> dict[str, Any]:
        """Values this step offers to the transformers that run for it.

        The intent builder forwards the result to every transformer's
        ``to_spec`` as its ``settings`` argument. Transformers that need
        nothing step-specific ignore it.

        This hook exists so the pipeline does not have to know which
        attributes a step or a transformer keeps. A step type that owns
        values a transformer consumes adds them here; a transformer that
        reads a key it needs declares a sensible default so it still
        works against a step type that does not provide it. The base
        returns only the motion value every step has, because the base
        step deliberately has no process attributes of its own.

        Machine values are not included: transformers receive the
        machine directly and read what they need from it.
        """
        return {"cut_speed": self.cut_speed}

    def aggregate_link_mode(self) -> LinkMode:
        """How the step aggregate joins this step's workpiece inputs.

        The aggregate runs each workpiece's ops in sequence within one
        group.  Steps that machine material must not join them with a
        plain travel: the tool stays down, so it would drag through
        the stock.  Such a step returns ``LinkMode.sequential`` with
        the clearance height it retracts to between workpieces.

        The base returns ``LinkMode.none()``, which concatenates the
        paths directly — what a laser wants, whose beam is off while
        travelling.  The aggregate suppresses sequential linking on a
        machine without a Z axis, where a retract cannot be expressed.
        """
        return LinkMode.none()

    def create_initial_ops(self) -> "Ops":
        """Build the initial Ops object with step-wide machine settings.

        The generic step has no process parameters of its own; domain
        bases (e.g. :class:`LaserStep`) override this to stamp their
        machine settings.
        """
        ops = Ops()
        if self.coolant_method is not CoolantMode.OFF:
            ops.set_coolant(self.coolant_method)
        return ops

    def apply_import_settings(self, settings: dict[str, Any]) -> None:
        """Apply importer-provided settings that this step owns.

        The settings dict uses the step's own attribute names
        (canonicalised by the importer). The base handles the shared
        motion settings; domain bases override this to apply their own
        process attributes and call ``super()``.
        """
        cut_speed = settings.get("cut_speed")
        if cut_speed is not None:
            self.set_cut_speed(cut_speed)

    def pop_legacy_image_edits(self) -> list[ImageEditStep]:
        """
        Image edits that an older file stored as a setting of this step.
        They are handed over once, after the document is loaded, to the
        document's workpieces; later calls return nothing.
        """
        return []

    def to_dict(self) -> dict:
        """Serializes the step and its configuration to a dictionary."""
        step_type = (
            self._original_step_type
            if self._original_step_type is not None
            else self.__class__.__name__
        )
        result = {
            "uid": self.uid,
            "type": "step",
            "step_type": step_type,
            "name": self.name,
            "typelabel": self.typelabel,
            "visible": self.visible,
            "enabled": self.enabled,
            "selected_head_uid": self.selected_head_uid,
            "color": self.color,
            "targets": [target.to_dict() for target in self.targets],
            "applied_recipe_uid": self.applied_recipe_uid,
            "per_workpiece_transformers_dicts": (
                self.per_workpiece_transformers_dicts
            ),
            "per_step_transformers_dicts": self.per_step_transformers_dicts,
            "pixels_per_mm": self.pixels_per_mm,
            "cut_speed": self.cut_speed,
            "max_cut_speed": self.max_cut_speed,
            "travel_speed": self.travel_speed,
            "max_travel_speed": self.max_travel_speed,
            "coolant_method": self.coolant_method.name,
            "children": [child.to_dict() for child in self.children],
        }
        result.update(self.extra)
        return result

    @classmethod
    def _serialized_keys(cls) -> frozenset[str]:
        """Keys this class handles in ``to_dict``/``from_dict``.

        Used solely for ``extra``-dict filtering: unknown keys from
        newer file versions are preserved in ``extra`` rather than
        silently dropped. Subclasses that serialize additional keys
        extend this via ``super()`` composition in the MRO.
        """
        return frozenset(
            {
                "uid",
                "type",
                "step_type",
                "name",
                "matrix",
                "typelabel",
                "visible",
                "enabled",
                "selected_laser_uid",
                "selected_head_uid",
                "color",
                "targets",
                "target_uids",
                "applied_recipe_uid",
                "modifiers_dicts",
                "per_workpiece_transformers_dicts",
                "per_step_transformers_dicts",
                "pixels_per_mm",
                "cut_speed",
                "max_cut_speed",
                "travel_speed",
                "max_travel_speed",
                "coolant_method",
                "children",
            }
        )

    @classmethod
    def get_default_transformers_dicts(cls) -> tuple[list, list]:
        """
        Returns default transformer configurations for this step type.

        Returns:
            A tuple of (per_workpiece_transformers_dicts,
            per_step_transformers_dicts) for new steps of this type.
            Subclasses should override this to provide their defaults.
        """
        return [], []

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Step":
        """Deserializes a Step instance from a dictionary."""
        extra = {
            k: v for k, v in data.items() if k not in cls._serialized_keys()
        }

        step_type_name = data.get("step_type")
        step_class = (
            step_registry.get(step_type_name) if step_type_name else None
        )

        if step_class is None:
            # Files written before ``step_type`` stored only the label,
            # so the label is the only identity available for them. Match
            # it against the classes' declared ``TYPELABEL``, never
            # against an instance's, because that one is translated.
            step_class = step_registry.get_by_label(data.get("typelabel"))

        if step_class is not None and step_class is not cls:
            return step_class.from_dict(data)

        if step_class is None:
            step_class = cls
            # Preserve the original step type name so a missing step
            # can be reported and round-tripped when the addon
            # providing it is not installed.
            original_step_type = step_type_name
        else:
            original_step_type = None

        # The label is display text, and display text is translated. It
        # is read back from the saved file so a step keeps the label it
        # was saved under, but it never identifies the class: a file
        # written in one language has to load in another.
        typelabel = data.get("typelabel") or step_class.TYPELABEL
        step = step_class(typelabel=typelabel, name=data.get("name"))
        if original_step_type:
            step._original_step_type = original_step_type
        step.uid = data["uid"]
        step.visible = data["visible"]
        # Files written before the split conflated the two flags: a
        # hidden step produced no output. Preserve that reading so an
        # old project keeps its job identical.
        step.enabled = data.get("enabled", data["visible"])
        step.selected_head_uid = data.get(
            "selected_head_uid", data.get("selected_laser_uid")
        )
        step.color = data.get("color")
        raw_targets = data.get("targets")
        if raw_targets is None:
            raw_targets = data.get("target_uids") or []
        step.targets = merge_targets(
            StepTarget.from_dict(each) for each in raw_targets
        )
        step.applied_recipe_uid = data.get("applied_recipe_uid")

        default_per_wp, default_per_step = (
            step_class.get_default_transformers_dicts()
        )
        step.per_workpiece_transformers_dicts = Step._merge_transformer_dicts(
            data.get("per_workpiece_transformers_dicts", []),
            default_per_wp,
        )
        step.per_step_transformers_dicts = Step._merge_transformer_dicts(
            data.get("per_step_transformers_dicts", []),
            default_per_step,
        )

        # Share dict references for transformers that appear in both lists
        step._unify_shared_transformers()

        step.pixels_per_mm = data.get("pixels_per_mm", (100, 100))
        step.max_cut_speed = data.get("max_cut_speed", step.max_cut_speed)
        step.max_travel_speed = data.get(
            "max_travel_speed", step.max_travel_speed
        )
        step.cut_speed = data.get("cut_speed", step.cut_speed)
        step.travel_speed = data.get("travel_speed", step.travel_speed)
        raw_coolant = data.get("coolant_method", CoolantMode.OFF.name)
        step.coolant_method = _COOLANT_MODE_BY_NAME.get(
            raw_coolant, CoolantMode.OFF
        )
        step.extra = extra
        return step

    @staticmethod
    def _merge_transformer_dicts(
        loaded: list[dict[str, Any]], defaults: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Merges loaded transformer dicts with defaults.

        Adds any transformers from defaults that are not present in loaded,
        preserving order where new transformers appear in the defaults list.
        """
        loaded_names = {t.get("name") for t in loaded if t.get("name")}
        result = list(loaded)
        for default_t in defaults:
            name = default_t.get("name")
            if name and name not in loaded_names:
                result.append(default_t)
        return result

    def _unify_shared_transformers(self):
        """
        Ensures transformers that appear in both lists share the same dict.

        Some transformers (like Optimize) are intended to be the same instance
        in both per_workpiece and per_step lists. This method detects such
        cases and unifies them to share the same dict reference.
        """
        per_wp_names = {
            t.get("name"): t
            for t in self.per_workpiece_transformers_dicts
            if t.get("name")
        }
        for i, t in enumerate(self.per_step_transformers_dicts):
            name = t.get("name")
            if name and name in per_wp_names:
                self.per_step_transformers_dicts[i] = per_wp_names[name]

    @property
    def original_step_type(self) -> str | None:
        """
        The step type name stored in the source document.

        When a step's class is not registered (e.g. because the addon
        providing it is not installed), ``from_dict`` preserves the
        original ``step_type`` so the missing feature can be reported
        and round-tripped. Registered steps return ``None``.
        """
        return self._original_step_type

    @property
    def setup(self) -> Optional["Setup"]:
        """Returns the setup of this step's workflow, if any."""
        workflow = self.workflow
        return workflow.setup if workflow else None

    @property
    def workflow(self) -> Optional["Workflow"]:
        """Returns the parent workflow, if it exists."""
        # Local import to prevent circular dependency at module load time
        from .workflow import Workflow

        if self.parent and isinstance(self.parent, Workflow):
            return cast(Workflow, self.parent)
        return None

    @property
    def show_general_settings(self) -> bool:
        """
        Returns whether general settings (power, speed, air assist) should be
        shown in the settings dialog. Override in subclasses to hide these
        settings when they don't apply.
        """
        return True

    def get_selected_head(self, machine: "Machine") -> Head | None:
        """
        Resolves and returns the selected head for this step, or None
        if the machine has no heads. Falls back to the first head on
        the machine if the selection is invalid or not set.
        """
        if self.selected_head_uid:
            for head in machine.heads:
                if head.uid == self.selected_head_uid:
                    return head
        # Fallback
        if machine.heads:
            return machine.heads[0]
        return None

    def set_selected_head_uid(self, uid: str | None):
        """
        Sets the UID of the head to be used by this step.
        """
        if self.selected_head_uid != uid:
            self.selected_head_uid = uid
            self.updated.send(self)

    def selected_workpieces(
        self, workpieces: Sequence["WorkPiece"]
    ) -> list["WorkPiece"]:
        """
        The given workpieces this step applies to, in input order.

        A target is a part or a group, so a group contributes every
        workpiece inside it: filtering by the raw uid list would miss
        the parts a group stands for. A uid that names nothing is
        skipped. An empty target list means the step applies to no
        workpieces.
        """
        covered = {wp.uid for wp in self.target_workpieces()}
        if not covered:
            # A detached step has no document to resolve a group in,
            # so only the uids it names directly can match.
            covered = set(self.target_uids)
        return [wp for wp in workpieces if wp.uid in covered]

    def selected_targets(
        self, targets: Sequence["DocItem"]
    ) -> list["DocItem"]:
        """The given targets this step applies to, in input order.

        A target is a part or a group; both are returned as they are
        given, because the assignment is the entry in this list rather
        than the parts it happens to cover.
        """
        uids = set(self.target_uids)
        return [item for item in targets if item.uid in uids]

    def target_workpieces(self) -> list["WorkPiece"]:
        """Every workpiece this step's targets cover, in target order.

        A group contributes the parts inside it, and a target's scope
        keeps only the parts from the source layers it names. A group
        target and the same parts listed individually run identical work.
        """
        workflow = self.workflow
        if workflow is not None:
            return workflow.step_workpieces(self)
        doc = self.doc
        if doc is None:
            return []
        workpieces: list[WorkPiece] = []
        for target in self.targets:
            item = doc.find_descendant_by_uid(target.uid)
            if isinstance(item, Group):
                parts = item.all_workpieces
            elif isinstance(item, WorkPiece):
                parts = [item]
            else:
                continue
            for part in parts:
                segment = part.source_segment
                layer_ids = (
                    segment.all_layer_ids if segment is not None else ()
                )
                if target.source_layer_ids and not target.covers(layer_ids):
                    continue
                workpieces.append(part)
        return list(dict.fromkeys(workpieces))

    def target_for(self, uid: str) -> StepTarget | None:
        """The target with the given uid, if this step has one."""
        return next(
            (target for target in self.targets if target.uid == uid), None
        )

    def set_targets(self, targets: Iterable[StepTarget]):
        """Sets the targets this step applies to, in order.

        Duplicate uids are merged so a step keeps one target per item;
        the first position wins and the scopes are combined. An empty
        list means the step applies to no parts.
        """
        normalized = merge_targets(targets)
        if self.targets == normalized:
            return
        self.targets = normalized
        self.updated.send(self)

    def add_target(self, target: StepTarget | str):
        """Adds a target, or merges its scope when the uid is present."""
        if isinstance(target, str):
            target = StepTarget(target)
        self.set_targets([*self.targets, target])

    def remove_target(self, uid: str):
        """Removes the target with the given uid."""
        if uid not in self.target_uids:
            return
        self.set_targets(
            target for target in self.targets if target.uid != uid
        )

    def clone(self, uid: str | None = None) -> "Step":
        """An unparented copy of this step, its configuration included.

        Used by a structure conversion that lays one step out per target,
        so the copy must be independent while keeping its identity where
        the caller wants it. Children are duplicated through the same
        round trip so a subclass that serializes extra state is covered.
        """
        clone = type(self).from_dict(self.to_dict())
        clone.uid = uid or str(uuid.uuid4())
        clone.children = [child.duplicate() for child in self.children]
        for child in clone.children:
            child.parent = clone
        return clone

    def effective_color(self, fallback: str) -> str:
        """This step's own color, or *fallback* when it has none.

        A step may be colored to stand out from its siblings; without
        one it uses the workflow's color, which is what the caller
        passes in.
        """
        return self.color or fallback

    def set_color(self, color: str | None):
        """Sets this step's own color, or None to use the workflow's.

        The value is normalized like every other stored color, so a
        name or a short form cannot reach the renderer's hex parser and
        fail there.
        """
        normalized = normalize_color(color)
        if self.color == normalized:
            return
        self.color = normalized
        self.updated.send(self)

    @property
    def target_uids(self) -> list[str]:
        """The uids this step's targets name, in target order."""
        return [target.uid for target in self.targets]

    @target_uids.setter
    def target_uids(self, uids: Sequence[str]):
        """Rebuilds the targets from uids, keeping each kept scope."""
        self.set_target_uids(list(uids))

    def set_target_uids(self, uids: list[str]):
        """Sets the targets from uids, keeping each kept target's scope.

        A uid that is already targeted keeps its scope, a new uid gets an
        unscoped target, and a uid that is left out is removed. Import and
        other scope-changing callers use :meth:`set_targets` instead.
        """
        normalized = list(dict.fromkeys(uids))
        if self.target_uids == normalized:
            return
        existing = {target.uid: target for target in self.targets}
        self.set_targets(
            existing.get(uid, StepTarget(uid)) for uid in normalized
        )

    def set_name(self, name: str):
        """Sets the step name.

        The ``name`` property sends ``renamed``; a rename is not a
        content change, so ``updated`` stays untouched.
        """
        self.name = name

    def set_cut_speed(self, speed: int):
        if self.cut_speed != speed:
            self.cut_speed = int(speed)
            self.updated.send(self)

    def set_enabled(self, enabled: bool):
        """Include or exclude this step's work in the generated job.

        Disabling a step is the model-level "do not produce": the
        pipelines treat it as absent. Hiding it (``set_visible``) only
        affects the canvas and the preview.
        """
        if self.enabled == enabled:
            return
        self.enabled = enabled
        self.updated.send(self)

    def set_travel_speed(self, speed: int):
        if self.travel_speed != speed:
            self.travel_speed = int(speed)
            self.updated.send(self)

    def set_coolant_method(self, mode: CoolantMode | str):
        """Sets the coolant method used while this step runs.

        Accepts the enum or its ``name`` string (as stored in varsets
        and recipes).
        """
        if isinstance(mode, str):
            mode = _COOLANT_MODE_BY_NAME.get(mode, CoolantMode.OFF)
        if self.coolant_method is not mode:
            self.coolant_method = mode
            self.updated.send(self)

    def get_unsupported_coolant_methods(
        self, machine: "Machine"
    ) -> tuple[CoolantMode, ...]:
        """Coolant methods this step uses that the machine's selected
        head does not support.

        ``CoolantMode.OFF`` is always supported, so it is never
        reported. Non-spindle heads (e.g. laser heads) have no coolant
        methods, so nothing is reported for them either.
        """
        if self.coolant_method is CoolantMode.OFF:
            return ()
        head = self.get_selected_head(machine)
        if not isinstance(head, SpindleHead):
            return ()
        if self.coolant_method in head.cooling_methods:
            return ()
        return (self.coolant_method,)

    def get_operation_mode_short(self) -> str | None:
        return None

    def get_operation_color(self, head) -> str | None:
        """Return the color used to represent this step's operation for
        the given head, or None when the step has no color.

        Domain bases override this (e.g. laser steps return the head's
        raster or cut color).
        """
        return None

    def get_summary(self) -> str:
        """Return a short human-readable summary for the UI.

        The generic step has no process parameters of its own, so it
        falls back to the type label. Domain bases (e.g.
        :class:`LaserStep`) override this to describe their process.
        """
        return self.typelabel

    def check(self, machine) -> list[str]:
        """Return a list of configuration warning strings for this step.

        The UI (step box, settings pages) surfaces these to flag issues
        such as a speed that exceeds the active machine's maximum.
        Subclasses extend this with their own warnings. ``machine`` may
        be None when no machine is configured.
        """
        warnings: list[str] = []
        if machine is None:
            return warnings
        if self.cut_speed > machine.max_cut_speed:
            warnings.append(
                _(
                    "Cut speed ({value}) exceeds the machine's "
                    "maximum ({max})."
                ).format(
                    value=format_value(self.cut_speed, "speed"),
                    max=format_value(machine.max_cut_speed, "speed"),
                )
            )
        if (
            machine.supports_travel_speed()
            and self.travel_speed > machine.max_travel_speed
        ):
            warnings.append(
                _(
                    "Travel speed ({value}) exceeds the machine's "
                    "maximum ({max})."
                ).format(
                    value=format_value(self.travel_speed, "speed"),
                    max=format_value(machine.max_travel_speed, "speed"),
                )
            )
        return warnings

    def dump(self, indent: int = 0):
        print("  " * indent, self.name)

    def is_position_sensitive(self) -> bool:
        """
        Returns True if workpiece position changes may affect the output.

        This is true when per-workpiece transformers are configured that
        depend on the workpiece's world position (e.g., crop-to-stock).
        """
        for t_dict in self.per_workpiece_transformers_dicts:
            if not t_dict.get("enabled", True):
                continue
            name = t_dict.get("name")
            if not name or not isinstance(name, str):
                continue
            transformer_cls = transformer_registry.get(name)
            if transformer_cls is None:
                continue
            if transformer_cls.POSITION_SENSITIVE:
                return True
        return False
