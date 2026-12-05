import logging
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from gettext import gettext as _
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Optional,
)

from blinker import Signal
from raygeo.driver.core.discovery.spec import DiscoverySpec
from raygeo.ops import Ops
from raygeo.ops.axis import Axis
from raygeo.ops.convert import Encoder
from raygeo.ops.state import PowerMode

from ...context import RayforgeContext
from ...core.varset import IntVar, VarSet
from ...pipeline.encode_inputs import build_gcode_spec, encode_ops
from ...shared.units.system import UnitSystem

if TYPE_CHECKING:
    from ...core.doc import Doc
    from ...pipeline.artifact.encoded import EncodedOutput
    from ..device.profile import DeviceProfile
    from ..models.dialect import GcodeDialect
    from ..models.head import Head
    from ..models.laser import Laser
    from ..models.machine import Machine
    from ..models.origin import Origin


logger = logging.getLogger(__name__)


class DriverPrecheckError(Exception):
    """Custom exception for non-fatal pre-flight check failures."""


class DriverSetupError(Exception):
    """Custom exception for driver setup failures."""


class DeviceConnectionError(Exception):
    """Custom exception for failures to communicate with a device."""


class ResourceBusyError(DeviceConnectionError):
    """
    Raised when attempting to connect to a resource (e.g. serial port)
    that is already in use by another configured machine.
    """

    def __init__(self, resource: str, owner_name: str):
        self.resource = resource
        self.owner_name = owner_name
        super().__init__(
            _(
                "Resource '{resource}' is currently in use by '{owner}'."
            ).format(resource=resource, owner=owner_name)
        )


class DriverMaturity(Enum):
    STABLE = auto()
    UNTESTED = auto()
    EXPERIMENTAL = auto()
    KNOWN_BUGGY = auto()


DRIVER_MATURITY_LABELS = {
    DriverMaturity.STABLE: "",
    DriverMaturity.UNTESTED: _(
        "This driver has not been tested. It may or may not "
        "work. Use it at your own risk."
    ),
    DriverMaturity.EXPERIMENTAL: _(
        "This driver is experimental and may have "
        "unresolved issues. Use it with caution."
    ),
    DriverMaturity.KNOWN_BUGGY: _(
        "This driver is experimental and almost certainly buggy. It may not "
        "work reliably. Use it at your own risk."
    ),
}


class ZHomingMode(Enum):
    """How the Z axis finds its reference position when homed."""

    SWITCH = "switch"
    PROBE = "probe"


Z_HOMING_MODE_LABELS = {
    ZHomingMode.SWITCH: _("Home Switch"),
    ZHomingMode.PROBE: _("Probe"),
}


class DeviceStatus(Enum):
    UNKNOWN = auto()
    IDLE = auto()
    RUN = auto()
    HOLD = auto()
    JOG = auto()
    ALARM = auto()
    DOOR = auto()
    CHECK = auto()
    HOME = auto()
    SLEEP = auto()
    TOOL = auto()
    QUEUE = auto()
    LOCK = auto()
    UNLOCK = auto()
    CYCLE = auto()
    TEST = auto()


# Translatable labels for DeviceStatus enums
DEVICE_STATUS_LABELS = {
    DeviceStatus.UNKNOWN: _("Unknown"),
    DeviceStatus.IDLE: _("Idle"),
    DeviceStatus.RUN: _("Run"),
    DeviceStatus.HOLD: _("Hold"),
    DeviceStatus.JOG: _("Jog"),
    DeviceStatus.ALARM: _("Alarm"),
    DeviceStatus.DOOR: _("Door"),
    DeviceStatus.CHECK: _("Check"),
    DeviceStatus.HOME: _("Home"),
    DeviceStatus.SLEEP: _("Sleep"),
    DeviceStatus.TOOL: _("Tool"),
    DeviceStatus.QUEUE: _("Queue"),
    DeviceStatus.LOCK: _("Lock"),
    DeviceStatus.UNLOCK: _("Unlock"),
    DeviceStatus.CYCLE: _("Cycle"),
    DeviceStatus.TEST: _("Test"),
}


@dataclass
class DeviceError:
    """Error with code, title and description."""

    code: int
    title: str
    description: str


Pos = tuple[float | None, ...]  # x, y, z[, a] in mm

MOVE_TO_SPEED_MM_MIN = 1500  # Fixed speed for absolute move commands


@dataclass
class DeviceState:
    """Represents the complete state of a device at a moment in time."""

    status: DeviceStatus = DeviceStatus.UNKNOWN
    error: DeviceError | None = None
    machine_pos: Pos = (None, None, None)
    work_pos: Pos = (None, None, None)
    wco: Pos = (0.0, 0.0, 0.0)  # Work Coordinate Offset
    feed_rate: int | None = None
    spindle_speed: int | None = None
    buffer_available: int | None = None
    buffer_rx_available: int | None = None


@dataclass
class PWMParams:
    """PWM configuration reported by a driver for a laser head."""

    frequency: int
    max_frequency: int
    pulse_width: int
    min_pulse_width: int
    max_pulse_width: int


def pwm_varset(params: PWMParams) -> VarSet:
    """Build the PWM frequency / pulse-width settings VarSet."""
    return VarSet(
        vars=[
            IntVar(
                key="frequency",
                label=_("Frequency"),
                description=_("PWM frequency in Hz"),
                default=params.frequency,
                min_val=1,
                max_val=params.max_frequency,
            ),
            IntVar(
                key="pulse_width",
                label=_("Pulse Width"),
                description=_("Pulse width in microseconds"),
                default=params.pulse_width,
                min_val=params.min_pulse_width,
                max_val=params.max_pulse_width,
            ),
        ]
    )


FRAME_LAYER_UID = "rayforge-frame"
FRAME_WORKPIECE_UID = "rayforge-frame-workpiece"

# A frame corner in command space: (x, y, extra_axes). The extra-axes
# dict carries rotary degrees for rotary frames; it is None for flat
# frames.
FrameCorner = tuple[float, float, dict[Axis, float] | None]


def build_frame_ops(
    corners: Sequence[FrameCorner],
    speed_mm_per_min: float,
    head_uid: str | None,
    repeat_count: int = 1,
    corner_pause_s: float = 0.0,
    power_fraction: float = 0.0,
) -> Ops:
    """Build a frame trace as a well-formed job opstream.

    The frame is emitted as a structured job (job → layer → workpiece)
    so controllers that require valid layer structure can encode it.
    The state ops live inside the workpiece because layer-scoped
    settings require an active layer. The trace repeats per
    *repeat_count* without duplicating the structural markers.
    """
    frame_ops = Ops()
    frame_ops.job_start()
    frame_ops.layer_start(FRAME_LAYER_UID)
    frame_ops.workpiece_start(FRAME_WORKPIECE_UID)
    if head_uid is not None:
        frame_ops.set_head(head_uid)
    # Zero frame power is valid: the frame traces the outline with
    # the beam off (e.g. for machines with an auxiliary alignment
    # laser). The encoder omits the laser-on command at 0% power.
    frame_ops.set_power(power_fraction)
    # Framing traces at fixed speed steps and on some controllers
    # a stationary M4 emits no beam at all, so always frame with
    # constant power (M3).
    frame_ops.set_power_mode(PowerMode.CONSTANT)
    frame_ops.set_feed_rate(speed_mm_per_min)
    # Travel to the first corner once, then trace the closed outline
    # continuously. A move_to between segments would turn the laser
    # off and on at every corner, which the controller turns into a
    # visible stop-and-go (most obvious on the many-corner hull
    # frame).
    first = corners[0]
    frame_ops.move_to(first[0], first[1], extra=first[2])
    for _repeat in range(max(1, repeat_count)):
        for corner in corners[1:]:
            frame_ops.line_to(corner[0], corner[1], extra=corner[2])
            if corner_pause_s > 0:
                frame_ops.dwell(corner_pause_s * 1000)
    frame_ops.workpiece_end(FRAME_WORKPIECE_UID)
    frame_ops.layer_end(FRAME_LAYER_UID)
    frame_ops.job_end()
    return frame_ops


class Driver(ABC):
    """
    Abstract base class for all drivers.
    All drivers must provide the following methods:

       setup()
       cleanup()
       connect()
       run()
       move_to()

    All drivers provide the following signals:
       state_changed: emitted when the DeviceState changes
       command_status_changed: to monitor a command that was sent
       connection_status_changed: signals connectivity changes
       probe_status_changed: emits status during a probing cycle
       wcs_updated: emitted when work coordinate system data is updated
    """

    label: str
    subtitle: str
    supports_settings: bool = False
    # Drivers that send files via the network may not be able to
    # report granular progress updates during the execution of a job.
    reports_granular_progress: bool = False
    # When True, a send only stages the job on the machine and leaves
    # starting it to the operator at its own panel (e.g. a print
    # queue). The UI then reports the upload as the job's result
    # instead of implying the machine is now working.
    requires_manual_start: bool = False
    uses_gcode: bool = True
    maturity: DriverMaturity = DriverMaturity.STABLE
    supports_probing: bool = False
    # When True, the firmware applies its own overscan, so Rayforge's
    # OverscanTransformer would double it up and should be skipped.
    native_overscan: bool = False
    # When True, the driver can query the device to detect its
    # native unit system (metric vs imperial).
    supports_unit_detection: bool = False
    # When True, the driver can raster the multi-depth ("Multiple
    # Depths") depth mode, which requires emitting per-level tool
    # passes. Drivers without it exclude the mode from raster steps.
    supports_multi_depth_raster: ClassVar[bool] = True
    # Everything the driver declares about discoverability: what its
    # devices look like on the wire and on the network, composed of
    # per-channel recognizers. When set, the driver participates in
    # automatic device discovery (see
    # rayforge.machine.discovery). Serial-only drivers declare only
    # the serial recognizer; network drivers only the mDNS one.
    DISCOVERY: ClassVar[DiscoverySpec | None] = None
    # The Z homing modes the driver can perform. The first entry is
    # the default for machines that have not chosen a mode.
    z_homing_modes: ClassVar[tuple[ZHomingMode, ...]] = (ZHomingMode.SWITCH,)
    # The coordinate origins the controller can use, in preference
    # order. The machine's origin is constrained to this set: drivers
    # whose protocol fixes the layout (e.g. print-job devices that
    # only address a top-left page) narrow it, and the setting then
    # offers only those choices instead of letting the user pick a
    # value that cannot be encoded.
    supported_origins: ClassVar[tuple["Origin", ...] | None] = None

    @classmethod
    def resolve_origin(cls, origin: "Origin") -> "Origin":
        """
        Returns the origin to use for a requested one.

        Keeps *origin* when the driver supports it, otherwise falls
        back to the driver's first supported origin (or the requested
        one when the driver does not constrain the layout).
        """
        supported = cls.supported_origins
        if not supported or origin in supported:
            return origin
        return supported[0]

    @classmethod
    def supports_probing_for(cls, driver_args: dict[str, Any]) -> bool:
        """Whether probing is available for a specific configuration.

        Defaults to the class-level ``supports_probing``. Drivers whose
        capabilities depend on the configured device (e.g. a generic
        remote driver whose protocol is resolved at runtime) override
        this to inspect ``driver_args``. Callers that have the setup
        arguments should prefer this over the class attribute.
        """
        return cls.supports_probing

    @classmethod
    def resolve_z_homing_mode(cls, mode: ZHomingMode | None) -> ZHomingMode:
        """
        Returns the Z homing mode to use for a machine's chosen mode.

        Falls back to the driver's default when no mode was chosen or
        the driver does not support the chosen one.
        """
        if mode is not None and mode in cls.z_homing_modes:
            return mode
        return cls.z_homing_modes[0]

    def get_z_homing_mode(self) -> ZHomingMode:
        """Returns the Z homing mode configured for this machine."""
        return self.resolve_z_homing_mode(self._machine.z_homing_mode)

    @classmethod
    def supports_travel_speed(cls, dialect: "GcodeDialect | None") -> bool:
        """
        Whether the driver can emit travel moves at a configurable speed.

        Non-G-code drivers (e.g. binary protocols) always carry the
        travel speed in their command stream. G-code drivers depend on
        the dialect: the speed can only be emitted if the dialect's
        rapid-move template accepts an F parameter.
        """
        if not cls.uses_gcode:
            return True
        return bool(dialect and dialect.can_g0_with_speed)

    @classmethod
    def create_native_encoder(
        cls, machine: "Machine", doc: "Doc", ops: Ops
    ) -> "Encoder | None":
        """Return the native encoder for a job on *machine*.

        The result is raygeo's generic :class:`Encoder` wrapper, so the
        pipeline never learns which spec a driver encodes with. G-code
        drivers wrap the native ``GcodeSpec`` for their dialect;
        drivers with their own machine language override this and wrap
        their own spec. ``None`` means the driver has no native encoder
        and the pipeline falls back to :meth:`create_encoder`.
        """
        if not cls.uses_gcode:
            return None
        return Encoder(build_gcode_spec(machine, doc, ops))

    @property
    @abstractmethod
    def machine_space_wcs(self) -> str:
        """
        Returns the machine space coordinate system identifier.
        This is an immutable coordinate system with zero offset.
        """

    @property
    @abstractmethod
    def machine_space_wcs_display_name(self) -> str:
        """
        Returns a human-readable display name for the machine space
        coordinate system.
        """

    @property
    def supported_wcs(self) -> list[str]:
        """
        Returns the list of supported mutable Work Coordinate Systems.

        The first item should be the default WCS for this driver.
        Drivers may override this to provide driver-specific WCS names.
        """
        return ["G54", "G55", "G56", "G57", "G58", "G59"]

    def __init__(self, context: RayforgeContext, machine: "Machine"):
        self._context = context
        self._machine = machine
        self.state_changed = Signal()
        self.command_status_changed = Signal()
        self.connection_status_changed = Signal()
        self.settings_read = Signal()
        self.job_finished = Signal()
        self.probe_status_changed = Signal()
        self.wcs_updated = Signal()
        self.config_changed = Signal()
        self.config: dict[str, Any] = {}
        self.did_setup = False
        self.state: DeviceState = DeviceState()

    @property
    def dialect(self) -> "GcodeDialect":
        assert self._machine.dialect is not None
        return self._machine.dialect

    def _log_extra(self, category: str) -> dict[str, str | None]:
        """Helper to create log extra dict with machine_id and category."""
        return {
            "log_category": category,
            "machine_id": self._machine.id if self._machine else None,
        }

    def _to_machine_length(self, mm: float) -> float:
        """
        Convert a length in millimeters to the machine's native units.

        Returns the value unchanged for metric machines, and inches
        rounded to four decimal places for imperial machines. Used when
        sending dimensional values to the device (e.g. jog distances,
        WCS offsets).
        """
        scale = self._machine.unit_system.scale_from_mm
        if scale == 1.0:
            return mm
        return round(mm * scale, 4)

    def _to_machine_speed(self, mm_per_min: float) -> float:
        """
        Convert a speed in mm/min to the machine's native units per minute.

        Returns the value unchanged for metric machines, and inches per
        minute for imperial machines.
        """
        scale = self._machine.unit_system.scale_from_mm
        if scale == 1.0:
            return mm_per_min
        return round(mm_per_min * scale, 4)

    def _format_move_to(
        self,
        pos_x: float,
        pos_y: float,
        pos_z: float | None = None,
        speed: float | None = None,
    ) -> str:
        """
        Format an absolute positioning move for emission.

        Values are given in mm and converted to the machine's unit
        system. When a Z target is given it is carried in the same
        move via the dialect's travel_move template. The speed is
        given in mm/min and falls back to MOVE_TO_SPEED_MM_MIN.
        """
        if speed is None:
            speed = MOVE_TO_SPEED_MM_MIN
        z = self._to_machine_length(pos_z) if pos_z is not None else None
        return self.dialect.format_move_to(
            x=self._to_machine_length(pos_x),
            y=self._to_machine_length(pos_y),
            speed=self._to_machine_speed(speed),
            z=z,
        )

    def _from_machine_length(self, value: float) -> float:
        """
        Convert a length in the machine's native units back to millimeters.

        Used when interpreting positions reported by the device (e.g.
        status reports, probe results) which arrive in machine units.
        """
        return value / self._machine.unit_system.scale_from_mm

    @property
    def resource_uri(self) -> str | None:
        """
        Returns a unique identifier for the physical resource used by this
        driver (e.g. 'serial:///dev/ttyUSB0' or 'tcp://192.168.1.50:80').

        If multiple machines share this URI, the driver will prevent them
        from connecting simultaneously. Returns None if the driver does not
        lock a physical resource.
        """
        return None

    @classmethod
    @abstractmethod
    def precheck(cls, **kwargs: Any) -> None:
        """
        A non-blocking, static check of the configuration that can be run
        before driver instantiation. It should raise DriverPrecheckError
        on failure. These failures are considered non-fatal warnings.
        """

    @abstractmethod
    def _setup_implementation(self, **kwargs: Any) -> None:
        """
        Driver-specific setup implementation. Subclasses should override
        this method to perform their setup logic. If setup fails, this
        method should raise DriverSetupError.
        """

    def setup(self, **kwargs: Any):
        """
        The method will be invoked with a dictionary of values gathered
        from the UI, based on the VarSet returned by get_setup_vars().
        """
        assert not self.did_setup
        self.state.error = None
        try:
            self._setup_implementation(**kwargs)
        except DriverSetupError as e:
            logger.error(f"Setup failed: {e}")
            self.state.error = DeviceError(
                -999,
                str(e),
                _("Error during setup. You may need to edit device settings."),
            )
        except Exception as e:
            logger.exception("Unexpected error during driver setup")
            self.state.error = DeviceError(
                -999,
                str(e),
                _(
                    "Unexpected error during setup. You may need to edit "
                    "device settings."
                ),
            )
        self.did_setup = True

    async def cleanup(self):
        self.did_setup = False
        self.state.error = None

    def update_settings(self, **kwargs: Any) -> bool:
        """
        Informs a live driver that its setup arguments changed. Called
        in place of a teardown/rebuild whenever the machine's driver
        class is unchanged.

        Drivers that can absorb the change without dropping a running
        connection return True to stay alive; the new arguments are
        expected to be stored on the instance and take effect for
        subsequent operations or the next connection attempt. The
        default requests a rebuild, which tears down and re-creates the
        driver with the new arguments. Rebuild requests are debounced
        by the machine controller.
        """
        return False

    def refresh_dialect(self) -> None:
        """
        Informs a live driver that a dialect definition changed.

        Drivers that keep a resolved copy of the dialect's interactive
        command templates re-read them so manual commands use the
        edited templates without waiting for a reconnect or job. The
        default is a no-op for drivers that resolve the dialect per
        command.
        """

    @classmethod
    @abstractmethod
    def get_setup_vars(cls) -> "VarSet":
        """
        Returns a VarSet defining the parameters needed for setup().
        This is used to dynamically generate the user interface.
        """

    @classmethod
    async def probe(
        cls, context: "RayforgeContext", **kwargs: Any
    ) -> tuple["DeviceProfile", list[str]]:
        """
        Probe a device at the given connection parameters and return
        an auto-populated ``(DeviceProfile, warnings)`` tuple.
        Only called if supports_probing is True.

        Raises on connection failure or timeout.
        """
        raise NotImplementedError

    def supports_pwm(self, head: "Head") -> bool:
        """
        Returns whether the driver supports PWM for the given head.

        Subclasses may override this to report driver-specific support
        (e.g., PWM on Ruida CO2/fiber lasers but not diode lasers). The
        base implementation reports no PWM support.
        """
        return False

    def get_pwm_params(self, head: "Head") -> PWMParams | None:
        """
        Returns the PWM parameters reported by the driver for the given
        head, or None when the driver reports no PWM support.
        """
        return None

    async def detect_unit_system(self) -> UnitSystem | None:
        """
        Queries the device to detect its native unit system.

        Returns the detected ``UnitSystem``, or ``None`` when the
        driver cannot determine it (e.g. the device did not respond,
        or the firmware does not expose a unit-system setting).

        The base implementation always returns ``None``. Drivers that
        set ``supports_unit_detection = True`` should override this.

        This is called by the controller after a successful connection
        when ``machine.auto_detect_units`` is enabled.
        """
        return None

    @abstractmethod
    def get_setting_vars(self) -> list["VarSet"]:
        """
        Returns a VarSet defining the device's settings.
        The VarSet should define the settings but may have empty values.
        """

    async def connect(self) -> None:
        """
        Checks for resource conflicts with other machines, then establishes
        the connection via _connect_implementation().
        """
        my_uri = self.resource_uri
        if my_uri:
            # Check all other machines managed by the context
            # We access the internal dictionary to avoid overhead
            machines = self._context.machine_mgr.machines.values()
            for other_machine in machines:
                if other_machine is self._machine:
                    continue

                if (
                    other_machine.is_connected()
                    and other_machine.driver
                    and other_machine.driver.resource_uri == my_uri
                ):
                    raise ResourceBusyError(my_uri, other_machine.name)

        await self._connect_implementation()

    @abstractmethod
    async def _connect_implementation(self) -> None:
        """
        Establishes the connection and maintains it. i.e. auto reconnect.
        On errors or lost connection it should continue trying.
        """

    @abstractmethod
    async def run(
        self,
        encoded: "EncodedOutput",
        doc: "Doc",
        ops: "Ops",
        on_command_done: Callable[[int], None | Awaitable[None]] | None = None,
    ) -> None:
        """
        Executes the given encoded output.

        Args:
            encoded: The encoded output containing machine code and op map
            doc: The document context
            ops: The Ops object used to generate the encoded output.
            on_command_done: Optional sync or async callback called when each
                           command is done. Called with the op_index.
        """

    @abstractmethod
    async def run_raw(self, machine_code: str) -> None:
        """
        Executes a raw command (e.g. G-code if that is what the machine
        supports).

        Args:
            machine_code: The raw machine code to execute.
        """

    async def frame(
        self,
        corners: Sequence[FrameCorner],
        speed_mm_per_min: float,
        doc: "Doc",
        repeat_count: int = 1,
        corner_pause_s: float = 0.0,
        power_fraction: float = 0.0,
        on_command_done: Callable[[int], None | Awaitable[None]] | None = None,
    ) -> None:
        """
        Trace the given frame outline.

        The corners are given in command space, in trace order, with the
        outline closed (the first corner repeated last). Each corner is
        an ``(x, y, extra_axes)`` tuple; the extra-axes dict carries
        rotary degrees for rotary frames and is None for flat frames.

        The default implementation encodes a well-formed job opstream
        (job → layer → workpiece markers with the head state ops, then
        the trace) with the driver's native encoder spec and executes
        it like a minimal job. Drivers whose controllers frame better
        with protocol-native commands override this; e.g. the Ruida
        driver frames with beam-off absolute moves.

        All drivers receive the same corner list, so the rectangle and
        hull variants look identical from the UI. A driver may ignore
        *power_fraction* when its controller cannot modulate the beam
        while framing (Ruida always frames with the beam off), or reject
        framing when its protocol cannot receive a job at all (xTool M2).

        Args:
            corners: Absolute positions to trace, in order.
            speed_mm_per_min: Trace speed in mm/min.
            doc: The document context for the encoder.
            repeat_count: How often to trace the outline.
            corner_pause_s: Pause to make at each corner, in seconds.
            power_fraction: Laser power to trace with (0..1). Zero
                traces with the beam off.
            on_command_done: Optional sync or async callback called when
                each command is done. Called with the op index.
        """
        head = self._machine.get_default_laser_head()
        ops = build_frame_ops(
            corners,
            speed_mm_per_min,
            head_uid=head.uid if head is not None else None,
            repeat_count=repeat_count,
            corner_pause_s=corner_pause_s,
            power_fraction=power_fraction,
        )
        spec = self.create_native_encoder(self._machine, doc, ops)
        if spec is None:
            raise NotImplementedError(
                _("This driver cannot encode a frame outline.")
            )
        encoded = encode_ops(ops, spec)
        await self.run(encoded, doc, ops, on_command_done=on_command_done)

    @abstractmethod
    async def set_hold(self, hold: bool = True) -> None:
        """
        Sends a command to put the currently executing program on hold.
        If hold is False, sends the command to remove the hold.
        """

    @abstractmethod
    async def cancel(self, emergency: bool = False) -> None:
        """
        Sends a command to cancel the currently executing program.

        When *emergency* is True, the cancellation is the result of an
        unexpected error rather than a user-initiated stop, and drivers
        should additionally send their dialect's failsafe command.
        """

    def can_home(self, axis: Optional["Axis"] = None) -> bool:
        """
        Check if this device supports homing for the given axis or axes.

        Args:
            axis: Optional axis to check. If None, checks if any homing
                  is supported.

        Returns:
            True if the device supports homing the specified axis/axes,
            False otherwise
        """
        return True

    def can_frame(self) -> bool:
        """
        Whether the driver can trace the job outline (framing).

        Defaults to True: most controllers frame either with a
        dedicated move sequence or by running a beam-off job. Drivers
        whose protocol cannot trace at all override this to False so
        the Frame action is disabled instead of failing on click.
        """
        return True

    @abstractmethod
    async def home(self, axes: Optional["Axis"] = None) -> None:
        """
        Sends a command to home machine.

        Args:
            axes: Optional axis or combination of axes to home. If None,
                homes all axes. Can be a single Axis or multiple axes
                using binary operators (e.g. Axis.X|Axis.Y)
        """

    @abstractmethod
    async def move_to(
        self,
        pos_x: float,
        pos_y: float,
        pos_z: float | None = None,
        speed: float | None = None,
    ) -> None:
        """
        Moves to the given position. Values are given mm. When pos_z is
        given, it is targeted as an absolute Z position in the same move.
        The speed is given in mm/min and falls back to a driver default
        when None.
        """

    @abstractmethod
    async def select_tool(self, tool_number: int) -> None:
        """
        Sends a command to select a new tool/laser head by its number.
        """

    @abstractmethod
    async def read_settings(self) -> None:
        """
        Reads the configuration settings from the device.
        Upon completion, it should emit the `settings_read` signal with the
        retrieved settings as a dictionary.
        """

    @abstractmethod
    async def write_setting(self, key: str, value: Any) -> None:
        """
        Writes a single configuration setting to the device.
        """

    @abstractmethod
    async def clear_alarm(self) -> None:
        """
        Sends a command to clear any active alarm state.
        """

    @abstractmethod
    async def set_power(self, head: "Laser", percent: float) -> None:
        """
        Sets the laser power to the specified percentage of max power.

        Args:
            head: The laser head to control.
            percent: Power percentage (0-1.0). 0 disables power.
        """

    @abstractmethod
    async def set_focus_power(self, head: "Laser", percent: float) -> None:
        """
        Sets the laser power for focus mode.

        Some lasers use different commands for focusing vs cutting
        (e.g., M3 for constant power vs M4 for dynamic power).

        Args:
            head: The laser head to control.
            percent: Power percentage (0-1.0). 0 disables power.
        """

    def can_jog(self, axis: Optional["Axis"] = None) -> bool:
        """
        Check if this device supports jogging for the given axis or axes.

        Args:
            axis: Optional axis to check. If None, checks if any jogging
                  is supported.

        Returns:
            True if the device supports jogging the specified axis/axes,
            False otherwise
        """
        return False

    @abstractmethod
    async def jog(self, speed: int, **deltas: float) -> None:
        """
        Jogs the machine along specified axes.

        Args:
            speed: The jog speed in mm/min.
            **deltas: Keyword arguments where the key is the axis name
                      (e.g. 'x', 'y') and the value is the distance in mm.
        """

    @abstractmethod
    async def set_wcs_offset(
        self, wcs_slot: str, x: float, y: float, z: float | None
    ) -> None:
        """
        Sends a command to the controller to define the offset for a
        specific WCS slot (e.g. "G54").

        When *z* is ``None`` (a no-Z machine), the Z component is
        omitted from the emitted command.
        """

    @abstractmethod
    async def read_wcs_offsets(self) -> dict[str, Pos]:
        """
        Sends a command to query all current WCS offsets from the controller.

        Returns:
            A dictionary where keys are WCS slot names (e.g., "G54") and
            values are (x, y, z) offset tuples.
        """

    async def read_parser_state(self) -> str | None:
        """
        Sends a command to query the active G-code modal states, specifically
        to find the active coordinate system (e.g., "G54").

        Returns:
            The active WCS string if found, otherwise None.
        """
        return None

    async def select_wcs(self, wcs: str) -> None:
        """
        Selects the active Work Coordinate System on the controller.

        The default sends the WCS name as a raw command, which is the
        G-code selection (e.g. "G54") for GRBL and Smoothie. Drivers whose
        WCS names are not commands should override this method.

        Args:
            wcs: The WCS slot to select (e.g., "G54", "REF0", "MACHINE")
        """
        await self.run_raw(wcs)

    @abstractmethod
    async def run_probe_cycle(
        self, axis: Axis, target: float, feed_rate: int
    ) -> Pos | None:
        """
        Initiates a single probing move along the specified axis toward
        the given absolute coordinate in the active work coordinate
        system. The sign of *target* therefore indicates the direction
        relative to the current position.

        Args:
            axis: The axis to probe along.
            target: The coordinate to stop at, in mm.
            feed_rate: The speed of the probing move in mm/min.

        Returns:
            The absolute machine coordinates (x, y, z) of the trigger point,
            or None if the probe failed to trigger.
        """
