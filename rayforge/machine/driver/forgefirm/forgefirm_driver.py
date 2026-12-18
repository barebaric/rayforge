"""ForgeFirmDriver: runs Rayforge jobs with ForgeFIRM's job runner (POST /job).

Everything goes over the machine's HTTPS API with a scoped token; nothing
uses the Grbl Telnet port. The token needs these capabilities, ticked when
it is made on the control panel's System tab:
  read the machine (machine.read), follow events (events),
  run jobs (motion.job), and jog (motion.jog).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import time
from collections.abc import Awaitable, Callable
from gettext import gettext as _
from pathlib import Path
from typing import TYPE_CHECKING, Any

from raygeo.ops.axis import Axis

from ....config import CONFIG_DIR
from ....core.varset import HostnameVar, Var, VarSet
from ....core.varset.hostnamevar import is_valid_hostname_or_ip
from ...transport import TransportStatus
from ..driver import (
    DeviceError,
    DeviceStatus,
    Driver,
    DriverMaturity,
    DriverPrecheckError,
    DriverSetupError,
)
from .client import (
    ForgeFirmClient,
    ForgeFirmError,
    fetch_identity,
    parse_fingerprint,
)
from .program import ProgramError, prepare

if TYPE_CHECKING:
    from ....core.doc import Doc
    from ....core.ops import Ops
    from ....pipeline.artifact.encoded import EncodedOutput

logger = logging.getLogger(__name__)

JOB_NAME = "rayforge"
POLL_IDLE_S = 2.0
POLL_BUSY_S = 0.5
RECONNECT_MIN_S = 2.0
RECONNECT_MAX_S = 30.0
# How long a running job may go without an answer to GET /job before
# Rayforge stops waiting for it (the machine keeps the job either way).
JOB_CONTACT_LOST_S = 120.0


def _pin_file() -> Path:
    """Where fingerprints learned on first connect are kept, per host."""
    return CONFIG_DIR / "forgefirm_pins.json"


def load_pin(host: str) -> str | None:
    try:
        return json.loads(_pin_file().read_text()).get(host.lower())
    except (OSError, ValueError, AttributeError):
        return None


def save_pin(host: str, fingerprint: str) -> None:
    path = _pin_file()
    try:
        pins = json.loads(path.read_text())
        if not isinstance(pins, dict):
            pins = {}
    except (OSError, ValueError):
        pins = {}
    pins[host.lower()] = fingerprint
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(pins, indent=2))
    os.replace(tmp, path)


# Grbl's state words (as /motion/state reports them) to Rayforge's.
_STATUS = {
    "idle": DeviceStatus.IDLE,
    "run": DeviceStatus.RUN,
    "hold": DeviceStatus.HOLD,
    "jog": DeviceStatus.JOG,
    "alarm": DeviceStatus.ALARM,
    "door": DeviceStatus.DOOR,
    "check": DeviceStatus.CHECK,
    "home": DeviceStatus.HOME,
    "sleep": DeviceStatus.SLEEP,
    "tool": DeviceStatus.TOOL,
}


def _status_of(word: Any) -> DeviceStatus:
    key = str(word or "").split(":", 1)[0].strip().lower()
    return _STATUS.get(key, DeviceStatus.UNKNOWN)


class ForgeFirmJobError(Exception):
    """The machine refused or ended a job, with the machine's reason."""


class ForgeFirmDriver(Driver):
    label = _("ForgeFIRM (job upload)")
    subtitle = _("Glowforge with ForgeFIRM: upload each job whole over HTTPS")
    supports_settings = False
    reports_granular_progress = True
    uses_gcode = True
    maturity = DriverMaturity.EXPERIMENTAL

    def __init__(self, context: Any, machine: Any) -> None:
        super().__init__(context, machine)
        self._host = ""
        self._token = ""
        self._fingerprint = ""
        self._client: ForgeFirmClient | None = None
        self._loop_task: asyncio.Task | None = None
        self._busy = False  # a job or jog of ours is running
        self._abort_requested = False

    # -- configuration -------------------------------------------------

    @classmethod
    def get_setup_vars(cls) -> VarSet:
        return VarSet(
            vars=[
                HostnameVar(
                    key="host",
                    label=_("Hostname or IP address"),
                    description=_(
                        "The machine's address, e.g. 192.168.1.50 or "
                        "forgefirm-1a2b.lan"
                    ),
                ),
                Var(
                    key="token",
                    label=_("API token"),
                    var_type=str,
                    description=_(
                        "A token from the control panel's System tab (fft_ "
                        "and 32 hex digits) with "
                        "read, events, run jobs and jog ticked"
                    ),
                ),
                Var(
                    key="tls_fingerprint",
                    label=_("Certificate fingerprint"),
                    var_type=str,
                    default="",
                    optional=True,
                    description=_(
                        "The machine's SHA-256 certificate fingerprint, from "
                        "the panel's Setup card "
                        "or its /cert page. Left empty, it is read from the "
                        "machine on the first "
                        "connect and remembered, as SSH remembers a host."
                    ),
                ),
            ]
        )

    @classmethod
    def precheck(cls, **kwargs: Any) -> None:
        host = str(kwargs.get("host") or "")
        if host and not is_valid_hostname_or_ip(host):
            raise DriverPrecheckError(
                _("Invalid hostname or IP address: '{host}'").format(host=host)
            )
        token = str(kwargs.get("token") or "").strip()
        if token and not (token.startswith("fft_") and len(token) == 36):
            raise DriverPrecheckError(
                _("The API token is fft_ followed by 32 hexadecimal digits")
            )
        fp = str(kwargs.get("tls_fingerprint") or "").strip()
        if fp:
            try:
                parse_fingerprint(fp)
            except ForgeFirmError as err:
                raise DriverPrecheckError(str(err)) from err

    def _setup_implementation(self, **kwargs: Any) -> None:
        self._host = str(kwargs.get("host") or "").strip()
        self._token = str(kwargs.get("token") or "").strip()
        self._fingerprint = str(kwargs.get("tls_fingerprint") or "").strip()
        if not self._host:
            raise DriverSetupError(
                _("The machine's hostname must be configured.")
            )
        if not self._token:
            raise DriverSetupError(_("An API token must be configured."))

    def get_setting_vars(self) -> list[VarSet]:
        return []

    @property
    def machine_space_wcs(self) -> str:
        return "G53"

    @property
    def machine_space_wcs_display_name(self) -> str:
        return _("Machine coordinates")

    @property
    def resource_uri(self) -> str | None:
        return f"forgefirm://{self._host}" if self._host else None

    # -- connection ------------------------------------------------------

    def _connection(
        self, status: TransportStatus, message: str | None = None
    ) -> None:
        logger.info(
            "ForgeFIRM %s: %s%s",
            self._host,
            status.name,
            f" ({message})" if message else "",
        )
        self.connection_status_changed.send(
            self, status=status, message=message
        )

    def _publish(self) -> None:
        self.state_changed.send(self, state=self.state)

    async def _connect_implementation(self) -> None:
        if self._loop_task and not self._loop_task.done():
            return
        self._loop_task = asyncio.create_task(
            self._run_connection(), name=f"forgefirm {self._host}"
        )

    async def _pinned_fingerprint(self) -> str:
        """The configured fingerprint, else the one remembered for this host,
        else the machine's own word on the first connect, remembered from then
        on. Read over plain HTTP, that first word is trusted once only: a
        machine that later shows another certificate is refused until the
        fingerprint is entered in the settings."""
        if self._fingerprint:
            return self._fingerprint
        pinned = load_pin(self._host)
        if pinned:
            return pinned
        fingerprint = (await fetch_identity(self._host))["tls_fingerprint"]
        parse_fingerprint(fingerprint)
        save_pin(self._host, fingerprint)
        logger.warning(
            "ForgeFIRM %s: trusting certificate %s on first connect",
            self._host,
            fingerprint,
        )
        return fingerprint

    async def _run_connection(self) -> None:
        backoff = RECONNECT_MIN_S
        while True:
            self._connection(TransportStatus.CONNECTING)
            try:
                fingerprint = await self._pinned_fingerprint()
                if self._client is None:
                    self._client = ForgeFirmClient(
                        self._host, self._token, fingerprint
                    )
                # Proves the address, the pin and the token.
                await self._poll_once()
                self._connection(TransportStatus.CONNECTED)
                backoff = RECONNECT_MIN_S
                await self._follow_and_poll()
            except asyncio.CancelledError:
                raise
            except ForgeFirmError as err:
                self._lost(str(err))
                if err.status in (401, 403) or "fingerprint" in str(err):
                    # a setting to fix, not a blip: retry slowly
                    backoff = RECONNECT_MAX_S
                if self._client is not None and "fingerprint" in str(err):
                    await self._client.close()
                    self._client = None
            except Exception as err:  # a defect here must not end the loop
                logger.exception("ForgeFIRM %s: connection loop", self._host)
                self._lost(f"{type(err).__name__}: {err}")
            # Drop the session's sockets so the next pass starts clean (a job
            # in
            # progress keeps the client object; its next request reopens one).
            if self._client is not None:
                await self._client.close()
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, RECONNECT_MAX_S)

    def _lost(self, message: str) -> None:
        self.state.status = DeviceStatus.UNKNOWN
        self._publish()
        self._connection(TransportStatus.ERROR, message)

    async def _follow_and_poll(self) -> None:
        """Follow /events and poll the position until either stops; the
        other is
        cancelled and awaited, so no stream or poller outlives the pass."""
        tasks = [
            asyncio.create_task(
                self._follow_events(), name="forgefirm events"
            ),
            asyncio.create_task(self._poll_position(), name="forgefirm poll"),
        ]
        try:
            done, _pending = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        for t in done:
            t.result()  # raises what ended it
        raise ForgeFirmError("the connection to the machine ended")

    async def _poll_once(self) -> None:
        st = await self._require_client().motion_state()
        mpos = st.get("mpos") or [None, None, None]
        pos = tuple(
            float(v) if isinstance(v, (int, float)) else None
            for v in (list(mpos) + [None] * 3)[:3]
        )
        self.state.machine_pos = pos
        self.state.work_pos = pos  # ForgeFIRM jobs run without work offsets
        self.state.status = _status_of(st.get("state"))
        self._publish()

    async def _poll_position(self) -> None:
        while True:
            await asyncio.sleep(
                POLL_BUSY_S
                if self._busy
                or self.state.status
                in (DeviceStatus.RUN, DeviceStatus.JOG, DeviceStatus.HOLD)
                else POLL_IDLE_S
            )
            await self._poll_once()

    async def _follow_events(self) -> None:
        self._require_client()
        async for name, data in self._require_client().events():
            if name == "bye":
                raise ForgeFirmError(
                    "the machine ended the event stream: another client at "
                    "this address opened one"
                )
            if name == "job.paused":
                logger.info(
                    "ForgeFIRM: job paused (%s)", data.get("reason", "?")
                )
                self.state.status = DeviceStatus.HOLD
                self._publish()
            elif name == "alarm":
                self.state.status = DeviceStatus.ALARM
                self.state.error = DeviceError(
                    int(data.get("code") or 0),
                    _("Controller alarm"),
                    _("Alarm {code}").format(code=data.get("code", "?")),
                )
                self._publish()
            elif name == "cooling.verdict" and data.get("verdict") not in (
                None,
                "OK",
            ):
                logger.warning(
                    "ForgeFIRM: cooling verdict %s", data.get("verdict")
                )

    async def cleanup(self) -> None:
        if self._loop_task:
            self._loop_task.cancel()
            await asyncio.gather(self._loop_task, return_exceptions=True)
            self._loop_task = None
        if self._client:
            await self._client.close()
            self._client = None
        self._connection(TransportStatus.DISCONNECTED)
        await super().cleanup()

    def _require_client(self) -> ForgeFirmClient:
        if self._client is None:
            raise ForgeFirmError(_("Not connected to the machine"))
        return self._client

    # -- jobs ------------------------------------------------------------

    async def run(
        self,
        encoded: EncodedOutput,
        doc: Doc,
        ops: Ops,
        on_command_done: Callable[[int], None | Awaitable[None]] | None = None,
    ) -> None:
        client = self._require_client()
        try:
            program = prepare(encoded.text)
        except ProgramError as err:
            raise ForgeFirmJobError(str(err)) from err

        op_map = encoded.op_map
        ops_for_line = [
            op_map.op_for_line(src) for src in program.source_lines
        ]

        async def done(op_index: int) -> None:
            if on_command_done is None:
                return
            result = on_command_done(op_index)
            if inspect.isawaitable(result):
                await result

        self._busy, self._abort_requested = True, False
        reported, last_op = 0, None
        posted = finished = False
        try:
            try:
                record = await client.post_job(
                    JOB_NAME, program.text, unlock=True
                )
            except ForgeFirmError as err:
                raise ForgeFirmJobError(str(err)) from err
            posted = True
            if record.get("state") == "failed":
                finished = True
                raise ForgeFirmJobError(
                    record.get("reason") or _("The machine refused the job")
                )
            logger.info(
                "ForgeFIRM: uploaded %d lines; waiting for the button press",
                program.line_count,
            )
            last_contact = time.monotonic()
            while True:
                try:
                    record = await client.job()
                except ForgeFirmError as err:
                    # A blip: the machine plays the job whether or not we hear
                    # from it.
                    if time.monotonic() - last_contact > JOB_CONTACT_LOST_S:
                        raise ForgeFirmJobError(
                            _(
                                "Lost contact with the machine ({err}); the "
                                "job may still be "
                                "running on it"
                            ).format(err=err)
                        ) from err
                    logger.warning(
                        "ForgeFIRM: job status unavailable, retrying: %s", err
                    )
                    await asyncio.sleep(POLL_IDLE_S)
                    continue
                last_contact = time.monotonic()
                acked = min(int(record.get("acked") or 0), program.line_count)
                for i in range(reported, acked):
                    op = ops_for_line[i]
                    if op is not None and op != last_op:
                        if last_op is not None:
                            await done(last_op)
                        last_op = op
                reported = acked
                # The record is the job playing or the last one, so after our
                # upload it reads running, done or failed; idle would mean the
                # machine restarted and lost it.
                state = record.get("state")
                if state == "done":
                    finished = True
                    if last_op is not None:
                        await done(last_op)
                    return
                if state in ("failed", "idle"):
                    finished = True
                    if self._abort_requested:
                        # Rayforge records a cancelled job, not a completed
                        # one.
                        raise asyncio.CancelledError("stopped by the user")
                    raise ForgeFirmJobError(
                        record.get("reason") or _("The machine ended the job")
                    )
                await asyncio.sleep(POLL_BUSY_S)
        except asyncio.CancelledError:
            if posted and not finished and not self._abort_requested:
                # Rayforge gave up on the job without Stop: stop the machine
                # too.
                try:
                    await asyncio.shield(client.abort_job())
                except (ForgeFirmError, asyncio.CancelledError) as err:
                    logger.warning(
                        "ForgeFIRM: abort after cancel failed: %s", err
                    )
            raise
        finally:
            self._busy = False
            self.job_finished.send(self)

    async def cancel(self, emergency: bool = False) -> None:
        self._abort_requested = True
        client = self._require_client()
        try:
            await client.abort_job()
        except ForgeFirmError as err:
            if err.status != 409:  # nothing of ours running
                raise
        try:
            await client.cancel_jog()
        except ForgeFirmError:
            pass

    async def run_raw(self, machine_code: str) -> None:
        """Run console commands as a small job (the runner refuses $)."""
        client = self._require_client()
        try:
            program = prepare(machine_code)
            record = await client.post_job(
                f"{JOB_NAME}-console",
                program.text,
                unlock=False,
                timeout_s=600,
            )
            while record.get("state") == "running":
                await asyncio.sleep(POLL_BUSY_S)
                record = await client.job()
        except (ProgramError, ForgeFirmError) as err:
            raise ForgeFirmJobError(str(err)) from err
        if record.get("state") != "done":
            raise ForgeFirmJobError(
                record.get("reason")
                or _("The machine did not run the command")
            )

    async def set_hold(self, hold: bool = True) -> None:
        raise NotImplementedError(
            _(
                "Press the button on the machine to pause or resume a "
                "ForgeFIRM job."
            )
        )

    # -- motion ------------------------------------------------------------

    def can_jog(self, axis: Axis | None = None) -> bool:
        return True

    async def jog(self, speed: int, **deltas: float) -> None:
        # ForgeFIRM's jog is always millimeters (it sends G91 G21 itself), so
        # no conversion to the machine's unit system.
        d = {k.lower(): float(v) for k, v in deltas.items()}
        self._busy = True
        try:
            await self._require_client().jog(
                x=d.get("x", 0.0),
                y=d.get("y", 0.0),
                z=d.get("z", 0.0),
                feed=float(speed) if speed else None,
            )
        finally:
            self._busy = False

    async def move_to(
        self,
        pos_x: float,
        pos_y: float,
        pos_z: float | None = None,
        speed: float | None = None,
    ) -> None:
        """Move by the distance from the head; ForgeFIRM jogs are relative."""
        await self._poll_once()
        x0, y0, z0 = self.state.machine_pos
        if x0 is None or y0 is None:
            raise ForgeFirmJobError(
                _("The machine did not report the head's position")
            )
        await self.jog(
            int(speed) if speed else 0,
            x=float(pos_x) - x0,
            y=float(pos_y) - y0,
            z=(float(pos_z) - z0)
            if (pos_z is not None and z0 is not None)
            else 0.0,
        )

    def can_home(self, axis: Axis | None = None) -> bool:
        return False

    async def home(self, axes: Axis | None = None) -> None:
        raise NotImplementedError(
            _(
                "Home the machine from its control panel; no API token can "
                "home it."
            )
        )

    # -- what ForgeFIRM's API does not offer ----------------------------------

    async def select_tool(self, tool_number: int) -> None:
        if tool_number not in (0, 1):
            raise NotImplementedError(_("The machine has one laser head."))

    async def clear_alarm(self) -> None:
        raise NotImplementedError(
            _("Clear the alarm from the machine's control panel.")
        )

    async def set_power(self, head: Any, percent: float) -> None:
        raise NotImplementedError(
            _("ForgeFIRM does not fire the laser outside a job.")
        )

    async def set_focus_power(self, head: Any, percent: float) -> None:
        raise NotImplementedError(
            _("ForgeFIRM does not fire the laser outside a job.")
        )

    async def read_settings(self) -> None:
        self.settings_read.send(self, settings=[])

    async def write_setting(self, key: str, value: Any) -> None:
        raise NotImplementedError(
            _("Change the machine's settings on its control panel.")
        )

    async def set_wcs_offset(
        self, wcs_slot: str, x: float, y: float, z: float | None
    ) -> None:
        raise NotImplementedError(
            _("ForgeFIRM jobs run in machine coordinates.")
        )

    async def read_wcs_offsets(self) -> dict[str, Any]:
        return {}

    async def run_probe_cycle(
        self, axis: Axis, max_travel: float, feed_rate: int
    ) -> Any:
        raise NotImplementedError(_("The machine has no probe."))
