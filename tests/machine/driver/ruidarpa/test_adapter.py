"""
Adapter tests for the RuidaRPAAdapter.

The adapter wraps either RpaDirectDriver (direct mode) or RpcRdDriver
(RPC/TUI mode) as ``_backend``. These tests mock the backend and verify
the adapter's public surface:

- Stop/cleanup regression: backend stop()/close() must actually run
- run routing: run() re-encodes ops into the backend GlueScript and
  runs via run_job()
- Jog speed tracking: move_to() reuses the last jog() speed (default 600
  before any jog) and a speed-only jog updates the stored speed
- Live bridge behavior per mode (no double-run in RPC mode)
- Fail-loud: backend jog/home failures propagate through the adapter
- set_wcs_offset failing loud while select_wcs still routes to run()
- mm fix: status positions are not divided by 1000
- Reconnect listener hygiene (unregister-before-register in direct mode)
- Connect-time head/tail clearing: both modes clear the wrapped
  GlueScript's head/tail scripts to []
- Paren-less backend property reads (``is_connected``)

No real network or Ruida hardware is used; the backends are
``unittest.mock`` mocks spec'd against the real backend classes.
"""

import asyncio
import contextlib
import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import chain, repeat
from unittest.mock import Mock, PropertyMock, call

import pytest
import pytest_asyncio
from raygeo.ops import Ops
from ruida_pa.rpalib.rpyc_client import RpcRdDriver
from ruida_pa.ruidadriver.rd_gluescript import GlueScript

from rayforge.core.doc import Doc
from rayforge.core.varset import (
    BoolVar,
    FloatVar,
    LabeledChoiceVar,
    SerialPortVar,
)
from rayforge.machine.driver.driver import (
    Axis,
    DeviceStatus,
    Driver,
    DriverPrecheckError,
    DriverSetupError,
    ZHomingMode,
)
from rayforge.machine.driver.ruidarpa import rpa_adapter
from rayforge.machine.driver.ruidarpa.rpa_adapter import (
    CONNECTION_AUTO,
    CONNECTION_NETWORK,
    CONNECTION_USB,
    DEFAULT_MAX_CUT_SPEED_MMPM,
    DEFAULT_MAX_TRAVEL_SPEED_MMPM,
    DEFAULT_RPC_TIMEOUT_S,
    PROTOCOL_TCP,
    PROTOCOL_UDP,
    RuidaRPAAdapter,
    _merged_machine_pos,
    _resolve_protocol,
    _unwrap_mm,
)
from rayforge.machine.driver.ruidarpa.rpa_direct_driver import (
    RpaDirectDriver,
)
from rayforge.machine.driver.ruidarpa.rpa_encoder import (
    DEFAULT_IMAGE_POWER_BIAS,
    DEFAULT_POWER_FLOOR,
)
from rayforge.machine.models.laser import Laser
from rayforge.machine.models.machine import Origin
from rayforge.machine.transport import TransportStatus
from rayforge.pipeline.artifact.encoded import EncodedOutput, MachineCodeOpMap

DIRECT_MODE = False
RPC_MODE = True


async def _wait_until(condition: Callable[[], bool], timeout: float = 2.0):
    """Poll ``condition`` until true, failing the test on timeout."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not condition():
        if loop.time() > deadline:
            pytest.fail("Timed out waiting for condition")
        await asyncio.sleep(0.01)


async def _run_connect_cycle(adapter: RuidaRPAAdapter, condition):
    """Run one connection-loop cycle through the real connect path.

    Starts ``_connect_implementation`` (the reconnection loop), waits
    until ``condition`` holds, then cancels the loop task so tests finish
    deterministically without depending on the 0.5s poll interval.
    """
    adapter._keep_running = True
    await adapter._connect_implementation()
    try:
        await _wait_until(condition)
    finally:
        adapter._keep_running = False
        task = adapter._connection_task
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


@pytest_asyncio.fixture
async def adapter_pair(
    isolated_context, isolated_machine, request, monkeypatch
):
    """Create a RuidaRPAAdapter whose backend is a mock for the mode.

    Parametrize with ``indirect=True`` over ``DIRECT_MODE`` (False) and
    ``RPC_MODE`` (True). Yields ``(adapter, backend_mock)``.

    Uses the isolated (mock-context) fixtures because the adapter only
    holds context/machine references; no TaskManager or context
    singleton is needed, keeping each test fast.
    """
    tui_mode = request.param
    machine = isolated_machine

    adapter = RuidaRPAAdapter(isolated_context, machine)
    adapter.setup(udp_host="127.0.0.1", tui=tui_mode)

    backend_cls = RpcRdDriver if tui_mode else RpaDirectDriver
    backend = Mock(spec=backend_cls)
    backend.start.return_value = True
    backend.is_connected = True
    backend.machine_status = {}
    backend.get_version.return_value = "0.22.0"
    if tui_mode:
        # RpcRdDriver self-connects in its constructor; patch the class
        # so the connection loop builds our mock instead of a real one.
        monkeypatch.setattr(rpa_adapter, "RpcRdDriver", lambda **kw: backend)
        # RpcRdDriver has no unregister surface; expose tracked mocks so
        # tests can assert the adapter never calls them.
        backend.unregister_status_listener = Mock()
        backend.unregister_error_listener = Mock()
        backend.unregister_reply_listener = Mock()
        # Spec exposure returns a truthy Mock for this property; default
        # it to no-mismatch so connect-path tests stay quiet.
        backend.version_mismatch = False
    adapter._backend = backend

    yield adapter, backend

    await adapter.cleanup()
    await machine.shutdown()


class TestClassAttributes:
    def test_supports_travel_speed(self):
        assert RuidaRPAAdapter.supports_travel_speed(None) is True

    def test_supports_travel_speed_default_false(self):
        assert Driver.supports_travel_speed(None) is False


class TestStopBackendRegression:
    """Stop/close must actually reach the backend (core bug fix)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_stop_rpc_calls_stop_and_close(self, adapter_pair):
        """RPC stop must call client.stop() and client.close()."""
        adapter, client = adapter_pair
        await adapter._stop_backend()
        client.stop.assert_called_once()
        client.close.assert_called_once()
        assert adapter._backend is client

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_stop_rpc_never_calls_unregister(self, adapter_pair):
        """RPC stop must not attempt any unregister_* calls."""
        adapter, client = adapter_pair
        await adapter._stop_backend()
        client.unregister_status_listener.assert_not_called()
        client.unregister_error_listener.assert_not_called()
        client.unregister_reply_listener.assert_not_called()
        assert adapter._backend is client

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_stop_direct_unregisters_stored_refs_then_stops(
        self, adapter_pair
    ):
        """Direct stop must unregister the stored listener refs, then stop."""
        adapter, backend = adapter_pair
        await adapter._stop_backend()
        backend.unregister_status_listener.assert_called_once_with(
            adapter._on_rpa_status
        )
        backend.unregister_error_listener.assert_called_once_with(
            adapter._on_rpa_error
        )
        backend.unregister_reply_listener.assert_called_once_with(
            adapter._on_rpa_reply
        )
        backend.stop.assert_called_once()
        assert adapter._backend is backend

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_stop_rpc_stop_raises_close_still_called(self, adapter_pair):
        """A raising stop() must not skip close() (dead transport)."""
        adapter, client = adapter_pair
        client.stop.side_effect = RuntimeError("transport dead")
        await adapter._stop_backend()
        client.stop.assert_called_once()
        client.close.assert_called_once()
        assert adapter._backend is client

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_stop_direct_stop_raises_cleanup_completes(
        self, adapter_pair
    ):
        """A raising stop() must not erase the preceding unregisters."""
        adapter, backend = adapter_pair
        backend.stop.side_effect = RuntimeError("transport dead")
        await adapter._stop_backend()
        backend.unregister_status_listener.assert_called_once_with(
            adapter._on_rpa_status
        )
        backend.unregister_error_listener.assert_called_once_with(
            adapter._on_rpa_error
        )
        backend.unregister_reply_listener.assert_called_once_with(
            adapter._on_rpa_reply
        )
        backend.stop.assert_called_once()
        assert adapter._backend is backend

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_stop_direct_unregister_raises_remaining_cleanup_runs(
        self, adapter_pair
    ):
        """A raising unregister must not skip the remaining cleanup."""
        adapter, backend = adapter_pair
        backend.unregister_status_listener.side_effect = RuntimeError(
            "listener registry dead"
        )
        await adapter._stop_backend()
        backend.unregister_error_listener.assert_called_once_with(
            adapter._on_rpa_error
        )
        backend.unregister_reply_listener.assert_called_once_with(
            adapter._on_rpa_reply
        )
        backend.stop.assert_called_once()
        assert adapter._backend is backend

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_cleanup_rpc_stops_and_closes(self, adapter_pair):
        """cleanup() must reach client.stop()/close()."""
        adapter, client = adapter_pair
        await adapter.cleanup()
        client.stop.assert_called_once()
        client.close.assert_called_once()
        assert adapter._backend is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_cleanup_direct_stops_backend(self, adapter_pair):
        """cleanup() must reach driver.stop()."""
        adapter, backend = adapter_pair
        await adapter.cleanup()
        backend.stop.assert_called_once()
        assert adapter._backend is None


class TestIsConnectedGating:
    """Backend ``is_connected`` is read paren-less and gates stop cleanup."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_stop_direct_disconnected_stops_without_unregister(
        self, adapter_pair
    ):
        """A disconnected driver skips unregister but still stops()."""
        adapter, backend = adapter_pair
        backend.is_connected = False
        await adapter._stop_backend()
        backend.unregister_status_listener.assert_not_called()
        backend.unregister_error_listener.assert_not_called()
        backend.unregister_reply_listener.assert_not_called()
        backend.stop.assert_called_once()
        assert adapter._backend is backend


class TestRunRouting:
    """run() replays the encoded transcript into the backend, then
    run_job()."""

    @staticmethod
    def _gluescript_backend() -> tuple[Mock, GlueScript]:
        """A spec'd mock delegating to a real GlueScript.

        The mock records every backend call while the side effects of
        stage_gluescript and new_gluescript replay into the real
        GlueScript, which is returned alongside for transcript
        assertions. run_job is recorded without delegation — plain
        GlueScript has no run_job; the driver classes provide it.
        """
        real = GlueScript()
        gs = Mock(spec=GlueScript)
        gs.stage_gluescript.side_effect = real.stage_gluescript
        gs.new_gluescript.side_effect = real.new_gluescript
        gs.run_job = Mock()
        return gs, real

    @staticmethod
    def _make_adapter(isolated_context, machine, tui_mode, gs):
        """Build an adapter whose backend authors into the real GlueScript."""
        adapter = RuidaRPAAdapter(isolated_context, machine)
        adapter.setup(udp_host="127.0.0.1", tui=tui_mode)
        if tui_mode:
            adapter._backend = gs
        else:
            driver = RpaDirectDriver()
            driver._driver = gs
            adapter._backend = driver
        return adapter

    @staticmethod
    def _job_ops(doc):
        ops = Ops()
        ops.job_start()
        ops.layer_start(layer_uid=doc.workflows[0].uid)
        ops.move_to(5.0, 5.0, 0.0)
        ops.line_to(10.0, 8.0, 0.0)
        ops.layer_end(layer_uid=doc.workflows[0].uid)
        ops.job_end()
        return ops

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_run_script_routes_to_backend_run(self, adapter_pair):
        """_run_script must call backend.run without job framing."""
        adapter, backend = adapter_pair
        await adapter._run_script(["PAUSE_JOB"])
        backend.run.assert_called_once_with(["PAUSE_JOB"], False)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tui_mode", [DIRECT_MODE, RPC_MODE], ids=["direct", "rpc"]
    )
    async def test_run_replays_transcript_and_runs_job(
        self, isolated_context, isolated_machine, tui_mode
    ):
        """run() must replay the encoded transcript into the backend and
        run it."""
        machine = isolated_machine
        gs, real = self._gluescript_backend()
        adapter = self._make_adapter(isolated_context, machine, tui_mode, gs)
        doc = Doc()
        ops = self._job_ops(doc)
        transcript = (
            "declare_job('Rayforge Job', 'MACHINE', [0.0, 0.0], "
            "1, 1, 0.0, 0.0)\n"
            "move_xy_to(5.0, 5.0)\n"
            "cut_xy_to(10.0, 8.0)\n"
            "end_job()"
        )
        encoded = EncodedOutput(text=transcript, op_map=MachineCodeOpMap())

        await adapter.run(encoded, doc, ops)

        gs.stage_gluescript.assert_called_once_with(transcript.splitlines())
        gs.run_job.assert_called_once_with()
        # The transcript was replayed into the backend GlueScript.
        assert any(line.startswith("declare_job(") for line in real.gluescript)

        await adapter.cleanup()
        await machine.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tui_mode", [DIRECT_MODE, RPC_MODE], ids=["direct", "rpc"]
    )
    async def test_run_empty_ops_skips_run_job(
        self, isolated_context, isolated_machine, tui_mode
    ):
        """run() with empty ops must not run a stale prior job."""
        machine = isolated_machine
        gs, _real = self._gluescript_backend()
        adapter = self._make_adapter(isolated_context, machine, tui_mode, gs)
        doc = Doc()
        encoded = EncodedOutput(text="", op_map=MachineCodeOpMap())

        await adapter.run(encoded, doc, Ops())

        gs.run_job.assert_not_called()

        await adapter.cleanup()
        await machine.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tui_mode", [DIRECT_MODE, RPC_MODE], ids=["direct", "rpc"]
    )
    async def test_run_replays_machine_space_transcript_for_top_right(
        self, isolated_context, isolated_machine, tui_mode
    ):
        """run() must replay the machine-space transcript verbatim, never
        re-encode the world-space ops (regression for the 180-degree
        rotation bug)."""
        machine = isolated_machine
        machine.set_origin(Origin.TOP_RIGHT)
        gs, real = self._gluescript_backend()
        adapter = self._make_adapter(isolated_context, machine, tui_mode, gs)
        doc = Doc()
        ops = self._job_ops(doc)  # world-space ops, NOT re-encoded
        transcript_lines = [
            (
                "declare_job('Rayforge Job', 'MACHINE', [0.0, 0.0], "
                "1, 1, 0.0, 0.0)"
            ),
            "move_xy_to(195.0, 195.0)",
            "cut_xy_to(190.0, 192.0)",
            "end_job()",
        ]
        encoded = EncodedOutput(
            text="\n".join(transcript_lines), op_map=MachineCodeOpMap()
        )

        try:
            await adapter.run(encoded, doc, ops)
        finally:
            await adapter.cleanup()
            await machine.shutdown()

        gs.stage_gluescript.assert_called_once_with(transcript_lines)
        gs.run_job.assert_called_once_with()
        # The backend transcript is exactly the machine-space transcript —
        # the old re-encode path would have produced world-space
        # move_xy_to(5.0, 5.0).
        assert real.gluescript == transcript_lines

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tui_mode", [DIRECT_MODE, RPC_MODE], ids=["direct", "rpc"]
    )
    async def test_run_failed_stage_calls_new_gluescript_then_raises(
        self, isolated_context, isolated_machine, tui_mode
    ):
        """A failed stage must tear down the backend then re-raise."""
        machine = isolated_machine
        gs, _real = self._gluescript_backend()
        gs.stage_gluescript.side_effect = RuntimeError("stage failed")
        adapter = self._make_adapter(isolated_context, machine, tui_mode, gs)
        doc = Doc()
        transcript = (
            "declare_job('Rayforge Job', 'MACHINE', [0.0, 0.0], "
            "1, 1, 0.0, 0.0)\n"
            "end_job()"
        )
        encoded = EncodedOutput(text=transcript, op_map=MachineCodeOpMap())

        with pytest.raises(RuntimeError, match="stage"):
            await adapter.run(encoded, doc, Ops())

        # The teardown must reset the backend after the stage failure.
        assert gs.new_gluescript.call_count >= 1

        await adapter.cleanup()
        await machine.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_run_raw_routes_through_run_with_checksum(
        self, adapter_pair
    ):
        """run_raw() must route through _run_script with auto_checksum=True."""
        adapter, backend = adapter_pair
        await adapter.run_raw("HOME_XY\nMOVE_NEAR_XY X=1.000mm Y=1.000mm")
        backend.run.assert_called_once_with(
            ["HOME_XY", "MOVE_NEAR_XY X=1.000mm Y=1.000mm"], True
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_set_hold_pause_calls_backend_pause(self, adapter_pair):
        """set_hold(True) must pause and transition to HOLD."""
        adapter, backend = adapter_pair
        state_mock = Mock()
        adapter.state_changed.send = state_mock
        await adapter.set_hold(True)
        backend.pause.assert_called_once_with()
        backend.run.assert_not_called()
        assert adapter.state.status == DeviceStatus.HOLD
        state_mock.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_set_hold_resume_calls_backend_resume(self, adapter_pair):
        """set_hold(False) must resume and transition to RUN."""
        adapter, backend = adapter_pair
        state_mock = Mock()
        adapter.state_changed.send = state_mock
        adapter._machine_paused = True
        adapter._machine_job_running = True
        adapter.state = replace(adapter.state, status=DeviceStatus.HOLD)
        await adapter.set_hold(False)
        backend.resume.assert_called_once_with()
        backend.run.assert_not_called()
        assert adapter.state.status == DeviceStatus.RUN
        state_mock.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_cancel_routes_to_stop_job(self, adapter_pair):
        """cancel() must stop the job via the live backend."""
        adapter, backend = adapter_pair
        await adapter.cancel()
        backend.stop_job.assert_called_once_with()
        backend.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_clear_alarm_routes_to_stop_job(self, adapter_pair):
        """clear_alarm() must stop the job via the live backend."""
        adapter, backend = adapter_pair
        await adapter.clear_alarm()
        backend.stop_job.assert_called_once_with()
        backend.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_set_power_is_unsupported(self, adapter_pair, caplog):
        """set_power() is unsupported — warn and send no command."""
        caplog.set_level(logging.WARNING, logger=rpa_adapter.logger.name)
        adapter, backend = adapter_pair
        head = Laser()
        await adapter.set_power(head, 0.5)
        backend.run.assert_not_called()
        assert any("set_power" in record.message for record in caplog.records)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_set_focus_power_is_unsupported(self, adapter_pair, caplog):
        """set_focus_power() is unsupported — warn and send no command."""
        caplog.set_level(logging.WARNING, logger=rpa_adapter.logger.name)
        adapter, backend = adapter_pair
        head = Laser()
        await adapter.set_focus_power(head, 0.25)
        backend.run.assert_not_called()
        assert any(
            "set_focus_power" in record.message for record in caplog.records
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    @pytest.mark.parametrize(
        "wcs", ["MACHINE", "ANCHOR", "CURRENT", "SET_POINT"]
    )
    async def test_select_wcs_valid_saves_selection(self, adapter_pair, wcs):
        """select_wcs() must record a supported WCS without sending scripts."""
        adapter, backend = adapter_pair
        await adapter.select_wcs(wcs)
        assert adapter._selected_wcs == wcs
        backend.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    @pytest.mark.parametrize("wcs", ["REF0", "REF1", "G55"])
    async def test_select_wcs_invalid_raises_value_error(
        self, adapter_pair, wcs
    ):
        """select_wcs() must reject unknown names without mutating state."""
        adapter, backend = adapter_pair
        with pytest.raises(ValueError, match="MACHINE"):
            await adapter.select_wcs(wcs)
        assert adapter._selected_wcs == "MACHINE"
        backend.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tui_mode", [DIRECT_MODE, RPC_MODE], ids=["direct", "rpc"]
    )
    async def test_run_applies_power_scaling_enabled_before_stage(
        self, isolated_context, isolated_machine, tui_mode
    ):
        """run() must apply the power_scaling_enabled flag to the backend
        before staging the transcript."""
        machine = isolated_machine
        machine.driver_args = {"power_scaling_enabled": False}
        gs, _real = self._gluescript_backend()
        adapter = self._make_adapter(isolated_context, machine, tui_mode, gs)
        doc = Doc()
        ops = self._job_ops(doc)
        transcript = (
            "declare_job('Rayforge Job', 'MACHINE', [0.0, 0.0], "
            "1, 1, 0.0, 0.0)\n"
            "move_xy_to(5.0, 5.0)\n"
            "cut_xy_to(10.0, 8.0)\n"
            "end_job()"
        )
        encoded = EncodedOutput(text=transcript, op_map=MachineCodeOpMap())

        await adapter.run(encoded, doc, ops)

        gs.set_power_scaling_enabled.assert_called_once_with(False)
        stage_call = call.stage_gluescript(transcript.splitlines())
        assert gs.mock_calls.index(call.set_power_scaling_enabled(False)) < (
            gs.mock_calls.index(stage_call)
        )

        await adapter.cleanup()
        await machine.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tui_mode", [DIRECT_MODE, RPC_MODE], ids=["direct", "rpc"]
    )
    async def test_run_power_scaling_enabled_defaults_to_true(
        self, isolated_context, isolated_machine, tui_mode
    ):
        """run() must enable power scaling when driver_args omit the key."""
        machine = isolated_machine
        machine.driver_args = {}
        gs, _real = self._gluescript_backend()
        adapter = self._make_adapter(isolated_context, machine, tui_mode, gs)
        doc = Doc()
        ops = self._job_ops(doc)
        transcript = (
            "declare_job('Rayforge Job', 'MACHINE', [0.0, 0.0], "
            "1, 1, 0.0, 0.0)\n"
            "end_job()"
        )
        encoded = EncodedOutput(text=transcript, op_map=MachineCodeOpMap())

        await adapter.run(encoded, doc, ops)

        gs.set_power_scaling_enabled.assert_called_once_with(True)

        await adapter.cleanup()
        await machine.shutdown()


class TestWcsHandling:
    """WCS selection and offset reads behave per the framework contract."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_set_wcs_offset_raises_not_implemented(self, adapter_pair):
        """set_wcs_offset must raise NotImplementedError (fail loud)."""
        adapter, _backend = adapter_pair
        with pytest.raises(NotImplementedError):
            await adapter.set_wcs_offset("SET_POINT", 1.0, 2.0, 3.0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_read_wcs_offsets_returns_four_slots(self, adapter_pair):
        """read_wcs_offsets() must return four zeroed slots and fire the
        signal."""
        adapter, _backend = adapter_pair
        received = []

        def _record_offsets(sender, offsets):
            received.append(offsets)

        adapter.wcs_updated.connect(_record_offsets)
        offsets = await adapter.read_wcs_offsets()
        assert offsets == {
            "MACHINE": (0.0, 0.0, 0.0),
            "ANCHOR": (0.0, 0.0, 0.0),
            "CURRENT": (0.0, 0.0, 0.0),
            "SET_POINT": (0.0, 0.0, 0.0),
        }
        assert received == [offsets]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_read_parser_state_returns_selected_wcs(self, adapter_pair):
        """read_parser_state() mirrors the selected WCS, default MACHINE."""
        adapter, _backend = adapter_pair
        assert await adapter.read_parser_state() == "MACHINE"
        await adapter.select_wcs("ANCHOR")
        assert await adapter.read_parser_state() == "ANCHOR"
        await adapter.select_wcs("SET_POINT")
        assert await adapter.read_parser_state() == "SET_POINT"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "active_wcs, expected",
        [("CURRENT", "CURRENT"), ("ANCHOR", "ANCHOR"), ("G54", "MACHINE")],
    )
    async def test_new_adapter_keeps_machine_wcs(
        self, isolated_context, isolated_machine, active_wcs, expected
    ):
        """A rebuilt adapter reports the machine's WCS, not MACHINE."""
        isolated_machine.active_wcs = active_wcs
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        assert await adapter.read_parser_state() == expected


class TestLiveBridgeRpc:
    """RPC live bridge uses client jog/home without double-running."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_home_uses_client_home_without_run(self, adapter_pair):
        """home() must call client.home and never run() its result."""
        adapter, client = adapter_pair
        await adapter.home()
        client.home.assert_called_once()
        client.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_home_z_uses_client_focus_z(self, adapter_pair):
        """home(Axis.Z) must call client.focus_z only."""
        adapter, client = adapter_pair
        await adapter.home(Axis.Z)
        client.focus_z.assert_called_once()
        client.home_z.assert_not_called()
        client.home.assert_not_called()
        client.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_home_xy_uses_client_home(self, adapter_pair):
        """home(Axis.X | Axis.Y) must call client.home."""
        adapter, client = adapter_pair
        await adapter.home(Axis.X | Axis.Y)
        client.home.assert_called_once()
        client.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_move_to_before_any_jog_uses_default_speed(
        self, adapter_pair
    ):
        """move_to() before any jog uses the default 600 mm/s speed."""
        adapter, client = adapter_pair
        await adapter.move_to(10.0, 20.0)
        client.jog_set_xy_speed.assert_called_once_with(600.0)
        client.jog_xy_to.assert_called_once_with(10.0, 20.0)
        client.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_jog_xy_uses_client_jog_xy_rel_without_run(
        self, adapter_pair
    ):
        """jog(x,y) must set speed then call client.jog_xy_rel."""
        adapter, client = adapter_pair
        await adapter.jog(speed=600, x=5.0, y=5.0)
        client.jog_set_xy_speed.assert_called_once_with(10.0)
        client.jog_xy_rel.assert_called_once_with(5.0, 5.0)
        client.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_jog_z_sets_speed_and_uses_client_jog_z_rel(
        self, adapter_pair
    ):
        """jog(z) must set the xy and z speeds and call client.jog_z_rel."""
        adapter, client = adapter_pair
        await adapter.jog(speed=600, z=3.0)
        client.jog_set_xy_speed.assert_called_once_with(10.0)
        client.jog_set_z_speed.assert_called_once_with(10.0)
        client.jog_z_rel.assert_called_once_with(3.0)
        client.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_jog_u_sets_speed_and_uses_client_jog_u_rel(
        self, adapter_pair
    ):
        """jog(u) must set the xy and u speeds and call client.jog_u_rel."""
        adapter, client = adapter_pair
        await adapter.jog(speed=600, u=4.0)
        client.jog_set_xy_speed.assert_called_once_with(10.0)
        client.jog_set_u_speed.assert_called_once_with(10.0)
        client.jog_u_rel.assert_called_once_with(4.0)
        client.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_jog_reasserts_xy_speed_every_jog(self, adapter_pair):
        """jog_set_xy_speed must re-run on every jog, not just the first."""
        adapter, client = adapter_pair
        await adapter.jog(speed=600, x=1.0)
        await adapter.jog(speed=600, y=2.0)
        client.jog_set_xy_speed.assert_has_calls([call(10.0), call(10.0)])
        client.jog_x_rel.assert_called_once_with(1.0)
        client.jog_y_rel.assert_called_once_with(2.0)
        client.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_move_to_uses_last_jog_speed(self, adapter_pair):
        """move_to() reuses the last jog() speed instead of a hardcoded one."""
        adapter, client = adapter_pair
        await adapter.jog(speed=600, x=1.0)
        await adapter.move_to(0.0, 0.0)
        await adapter.jog(speed=600, x=2.0)
        client.jog_set_xy_speed.assert_has_calls(
            [call(10.0), call(10.0), call(10.0)]
        )
        client.jog_xy_to.assert_called_once_with(0.0, 0.0)
        client.jog_x_rel.assert_has_calls([call(1.0), call(2.0)])
        client.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_speed_only_jog_records_speed_without_backend(
        self, adapter_pair
    ):
        """A delta-less jog must no-op on the backend but record speed."""
        adapter, client = adapter_pair
        await adapter.jog(speed=900)
        client.jog_set_xy_speed.assert_not_called()
        client.jog_xy_rel.assert_not_called()
        client.jog_z_rel.assert_not_called()
        client.jog_u_rel.assert_not_called()
        await adapter.move_to(0.0, 0.0)
        client.jog_set_xy_speed.assert_called_once_with(15.0)
        client.jog_xy_to.assert_called_once_with(0.0, 0.0)


class TestSingleAxisHome:
    """Homing one XY axis moves only that axis to its origin."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_home_x_moves_only_x(self, adapter_pair):
        """home(Axis.X) must jog X to 0 and leave Y alone."""
        adapter, backend = adapter_pair
        await adapter.home(Axis.X)
        backend.jog_x_to.assert_called_once_with(0.0)
        backend.jog_y_to.assert_not_called()
        backend.home.assert_not_called()
        backend.home_z.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_home_y_moves_only_y(self, adapter_pair):
        """home(Axis.Y) must jog Y to 0 and leave X alone."""
        adapter, backend = adapter_pair
        await adapter.home(Axis.Y)
        backend.jog_y_to.assert_called_once_with(0.0)
        backend.jog_x_to.assert_not_called()
        backend.home.assert_not_called()
        backend.home_z.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_home_x_and_z(self, adapter_pair):
        """home(Axis.X | Axis.Z) homes Z and moves only X in the plane."""
        adapter, backend = adapter_pair
        await adapter.home(Axis.X | Axis.Z)
        backend.jog_x_to.assert_called_once_with(0.0)
        backend.focus_z.assert_called_once()
        backend.home.assert_not_called()


class TestZHomingMode:
    """home(Axis.Z) follows the machine's Z homing mode."""

    def test_probe_is_the_default(self):
        """Machines without a chosen mode keep homing Z with the probe."""
        assert RuidaRPAAdapter.resolve_z_homing_mode(None) is (
            ZHomingMode.PROBE
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_switch_mode_uses_home_z(self, adapter_pair):
        """The home switch mode sends HOME_Z instead of auto-focus."""
        adapter, backend = adapter_pair
        adapter._machine.set_z_homing_mode(ZHomingMode.SWITCH)
        await adapter.home(Axis.Z)
        backend.home_z.assert_called_once()
        backend.focus_z.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_probe_mode_uses_focus_z(self, adapter_pair):
        """The probe mode runs the controller's auto-focus routine."""
        adapter, backend = adapter_pair
        adapter._machine.set_z_homing_mode(ZHomingMode.PROBE)
        await adapter.home(Axis.Z)
        backend.focus_z.assert_called_once()
        backend.home_z.assert_not_called()


class TestLiveBridgeDirect:
    """Direct live bridge delegates jog/home to the backend wrapper."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_home_calls_backend_home_without_run(self, adapter_pair):
        """home() must call backend.home, never backend.run."""
        adapter, backend = adapter_pair
        await adapter.home()
        backend.home.assert_called_once()
        backend.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_home_z_calls_backend_focus_z(self, adapter_pair):
        """home(Axis.Z) must call backend.focus_z only."""
        adapter, backend = adapter_pair
        await adapter.home(Axis.Z)
        backend.focus_z.assert_called_once()
        backend.home_z.assert_not_called()
        backend.home.assert_not_called()
        backend.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_move_to_before_any_jog_uses_default_speed(
        self, adapter_pair
    ):
        """move_to() before any jog uses the default 600 mm/s speed."""
        adapter, backend = adapter_pair
        await adapter.move_to(10.0, 20.0)
        backend.jog_set_xy_speed.assert_called_once_with(600.0)
        backend.jog_xy_to.assert_called_once_with(10.0, 20.0)
        backend.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_move_to_uses_last_jog_speed(self, adapter_pair):
        """move_to() reuses the last jog() speed instead of a hardcoded one."""
        adapter, backend = adapter_pair
        await adapter.jog(speed=600, x=1.0)
        await adapter.move_to(0.0, 0.0)
        await adapter.jog(speed=600, x=2.0)
        backend.jog_set_xy_speed.assert_has_calls(
            [call(10.0), call(10.0), call(10.0)]
        )
        backend.jog_xy_to.assert_called_once_with(0.0, 0.0)
        backend.jog_x_rel.assert_has_calls([call(1.0), call(2.0)])
        backend.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_jog_xy_sets_speed_and_uses_backend_jog_xy_rel(
        self, adapter_pair
    ):
        """jog(x,y) must set speed then call backend.jog_xy_rel."""
        adapter, backend = adapter_pair
        await adapter.jog(speed=600, x=5.0, y=5.0)
        backend.jog_set_xy_speed.assert_called_once_with(10.0)
        backend.jog_xy_rel.assert_called_once_with(5.0, 5.0)
        backend.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_jog_z_sets_xy_speed_then_z_speed_and_rel(
        self, adapter_pair
    ):
        """jog(z) must re-assert xy speed, then set z speed and jog_z_rel."""
        adapter, backend = adapter_pair
        await adapter.jog(speed=600, z=2.0)
        backend.jog_set_xy_speed.assert_called_once_with(10.0)
        backend.jog_set_z_speed.assert_called_once_with(10.0)
        backend.jog_z_rel.assert_called_once_with(2.0)
        backend.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_jog_x_sets_xy_speed_and_uses_backend_jog_x_rel(
        self, adapter_pair
    ):
        """jog(x) without y must set speed then call backend.jog_x_rel."""
        adapter, backend = adapter_pair
        await adapter.jog(speed=600, x=5.0)
        backend.jog_set_xy_speed.assert_called_once_with(10.0)
        backend.jog_x_rel.assert_called_once_with(5.0)
        backend.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_jog_y_sets_xy_speed_and_uses_backend_jog_y_rel(
        self, adapter_pair
    ):
        """jog(y) without x must set speed and call backend.jog_y_rel only."""
        adapter, backend = adapter_pair
        await adapter.jog(speed=600, y=5.0)
        backend.jog_set_xy_speed.assert_called_once_with(10.0)
        backend.jog_y_rel.assert_called_once_with(5.0)
        backend.jog_x_rel.assert_not_called()
        backend.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_jog_u_sets_speed_and_uses_backend_jog_u_rel(
        self, adapter_pair
    ):
        """jog(u) must set the xy and u speeds and call backend.jog_u_rel."""
        adapter, backend = adapter_pair
        await adapter.jog(speed=600, u=2.0)
        backend.jog_set_xy_speed.assert_called_once_with(10.0)
        backend.jog_set_u_speed.assert_called_once_with(10.0)
        backend.jog_u_rel.assert_called_once_with(2.0)
        backend.run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_speed_only_jog_records_speed_without_backend(
        self, adapter_pair
    ):
        """A delta-less jog must no-op on the backend but record speed."""
        adapter, backend = adapter_pair
        await adapter.jog(speed=900)
        backend.jog_set_xy_speed.assert_not_called()
        backend.jog_xy_rel.assert_not_called()
        backend.jog_z_rel.assert_not_called()
        backend.jog_u_rel.assert_not_called()
        await adapter.move_to(0.0, 0.0)
        backend.jog_set_xy_speed.assert_called_once_with(15.0)
        backend.jog_xy_to.assert_called_once_with(0.0, 0.0)


class TestFrame:
    """frame() traces the outline with beam-off absolute moves."""

    @staticmethod
    def _corners():
        return [
            (0.0, 0.0, None),
            (10.0, 0.0, None),
            (10.0, 5.0, None),
            (0.0, 5.0, None),
            (0.0, 0.0, None),
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_frame_moves_to_each_corner_in_order(self, adapter_pair):
        """Framing must jog to each corner in trace order, never cut."""
        adapter, backend = adapter_pair
        await adapter.frame(self._corners(), 3000, doc=None)
        backend.jog_xy_to.assert_has_calls(
            [
                call(0.0, 0.0),
                call(10.0, 0.0),
                call(10.0, 5.0),
                call(0.0, 5.0),
                call(0.0, 0.0),
            ]
        )
        assert backend.jog_xy_to.call_count == 5

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_frame_sets_speed_before_each_move(self, adapter_pair):
        """The frame speed (mm/min → mm/s) must be applied to the moves."""
        adapter, backend = adapter_pair
        await adapter.frame(self._corners(), 3000, doc=None)
        backend.jog_set_xy_speed.assert_has_calls([call(50.0)] * 5)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_frame_repeats_the_outline(self, adapter_pair):
        """repeat_count=2 must trace the outline twice."""
        adapter, backend = adapter_pair
        await adapter.frame(self._corners(), 3000, doc=None, repeat_count=2)
        assert backend.jog_xy_to.call_count == 10

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_frame_pauses_between_corners(self, adapter_pair, mocker):
        """A positive corner pause must sleep once per corner."""
        adapter, _backend = adapter_pair
        sleep_spy = mocker.spy(asyncio, "sleep")
        await adapter.frame(
            self._corners(), 3000, doc=None, corner_pause_s=0.01
        )
        assert sleep_spy.call_count == 5

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_frame_emits_job_finished(self, adapter_pair):
        """Framing must signal job_finished when the trace is done."""
        adapter, _backend = adapter_pair
        finished = []

        def on_finished(sender):
            finished.append(sender)

        adapter.job_finished.connect(on_finished)
        await adapter.frame(self._corners(), 3000, doc=None)
        assert finished == [adapter]


class TestFailLoud:
    """Backend jog/home failures must propagate through the adapter."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_jog_propagates_backend_failure(self, adapter_pair):
        """A raising jog_set_xy_speed must surface as RuntimeError."""
        adapter, backend = adapter_pair
        backend.jog_set_xy_speed.side_effect = RuntimeError("jog failed")
        with pytest.raises(RuntimeError, match="jog failed"):
            await adapter.jog(speed=600, x=1.0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_home_propagates_backend_failure(self, adapter_pair):
        """A raising home must surface as RuntimeError."""
        adapter, backend = adapter_pair
        backend.home.side_effect = RuntimeError("home failed")
        with pytest.raises(RuntimeError, match="home failed"):
            await adapter.home()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_move_to_propagates_backend_failure(self, adapter_pair):
        """A raising jog_xy_to must surface as RuntimeError."""
        adapter, backend = adapter_pair
        backend.jog_xy_to.side_effect = RuntimeError("move failed")
        with pytest.raises(RuntimeError, match="move failed"):
            await adapter.move_to(0.0, 0.0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_jog_z_propagates_backend_failure(self, adapter_pair):
        """A raising jog_z_rel must surface as RuntimeError."""
        adapter, backend = adapter_pair
        backend.jog_z_rel.side_effect = RuntimeError("z jog failed")
        with pytest.raises(RuntimeError, match="z jog failed"):
            await adapter.jog(speed=600, z=1.0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_jog_u_propagates_backend_failure(self, adapter_pair):
        """A raising jog_u_rel must surface as RuntimeError."""
        adapter, backend = adapter_pair
        backend.jog_u_rel.side_effect = RuntimeError("u jog failed")
        with pytest.raises(RuntimeError, match="u jog failed"):
            await adapter.jog(speed=600, u=1.0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_jog_x_propagates_backend_failure(self, adapter_pair):
        """A raising jog_x_rel must surface as RuntimeError."""
        adapter, backend = adapter_pair
        backend.jog_x_rel.side_effect = RuntimeError("x jog failed")
        with pytest.raises(RuntimeError, match="x jog failed"):
            await adapter.jog(speed=600, x=1.0)


class TestStatusMmFix:
    """Status positions arrive in mm and must not be divided by 1000."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_position_tuple_not_divided_by_1000(self, adapter_pair):
        """A float_mm tuple position must pass through unchanged."""
        adapter, _backend = adapter_pair
        adapter._on_rpa_status(
            {
                "POSITION_X": (123.456, "X"),
                "POSITION_Y": (45.678, "Y"),
                "POSITION_Z": (7.89, "Z"),
            }
        )
        assert adapter.state.machine_pos == (123.456, 45.678, 7.89)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_plain_float_position_passes_through(self, adapter_pair):
        """A bare float position must pass through unchanged."""
        adapter, _backend = adapter_pair
        adapter._on_rpa_status(
            {
                "POSITION_X": 12.5,
                "POSITION_Y": 34.5,
                "POSITION_Z": 56.5,
            }
        )
        assert adapter.state.machine_pos == (12.5, 34.5, 56.5)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_partial_position_keeps_other_axes(self, adapter_pair):
        """A missing axis must retain the previously reported value."""
        adapter, _backend = adapter_pair
        adapter.state = replace(adapter.state, machine_pos=(10.0, 20.0, 30.0))
        adapter._on_rpa_status({"POSITION_X": (1.0, "X")})
        assert adapter.state.machine_pos == (1.0, 20.0, 30.0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_partial_position_backfills_unreported_axes(
        self, adapter_pair
    ):
        """Axes never reported must become 0.0, not None."""
        adapter, _backend = adapter_pair
        adapter._on_rpa_status({"POSITION_Z": (7.5, "Z")})
        assert adapter.state.machine_pos == (0.0, 0.0, 7.5)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_repeated_position_does_not_re_emit(self, adapter_pair):
        """An identical position must not re-emit state_changed."""
        adapter, _backend = adapter_pair
        state_mock = Mock()
        adapter.state_changed.send = state_mock
        adapter._on_rpa_status({"POSITION_X": (1.0, "X")})
        state_mock.reset_mock()
        adapter._on_rpa_status({"POSITION_X": (1.0, "X")})
        state_mock.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_machine_status_dict_accepted(self, adapter_pair):
        """A machine-status-shaped dict must map status and preserve pos."""
        adapter, _backend = adapter_pair
        adapter._on_rpa_status(
            {
                "MACHINE_STATUS": 0,
                "MACHINE_STATUS_JOB_RUNNING": False,
                "MACHINE_STATUS_MOVING": False,
            }
        )
        assert adapter.state.status == DeviceStatus.IDLE
        assert adapter.state.machine_pos == (None, None, None)

    def test_unwrap_mm_tuple_returns_first_element(self):
        """_unwrap_mm must return the float first element of a tuple."""
        assert _unwrap_mm((12.5, "description")) == 12.5

    def test_unwrap_mm_plain_value_passes_through(self):
        """_unwrap_mm must pass bare floats through unchanged."""
        assert _unwrap_mm(12.5) == 12.5

    def test_merged_machine_pos_full_update_replaces_all_axes(self):
        """A complete update must replace every axis."""
        assert _merged_machine_pos((1.0, 2.0, 3.0), 4.0, 5.0, 6.0) == (
            4.0,
            5.0,
            6.0,
        )

    def test_merged_machine_pos_keeps_unspecified_axes(self):
        """None axes in the update must keep the current values."""
        assert _merged_machine_pos((1.0, 2.0, 3.0), None, 5.0, None) == (
            1.0,
            5.0,
            3.0,
        )

    def test_merged_machine_pos_backfills_unreported_axes(self):
        """Axes never reported (None in current) must become 0.0."""
        assert _merged_machine_pos((None, None, None), None, 5.0, None) == (
            0.0,
            5.0,
            0.0,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_job_running_not_paused_maps_to_run(self, adapter_pair):
        """Bool flags job_running + paused=False must map to RUN."""
        adapter, _backend = adapter_pair
        adapter._on_rpa_status(
            {
                "MACHINE_STATUS_JOB_RUNNING": True,
                "MACHINE_STATUS_PAUSED": False,
                "MACHINE_STATUS_MOVING": True,
            }
        )
        assert adapter.state.status == DeviceStatus.RUN

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_paused_maps_to_hold(self, adapter_pair):
        """Bool flag paused=True must map to HOLD."""
        adapter, _backend = adapter_pair
        adapter._on_rpa_status(
            {
                "MACHINE_STATUS_JOB_RUNNING": True,
                "MACHINE_STATUS_PAUSED": True,
            }
        )
        assert adapter.state.status == DeviceStatus.HOLD

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_not_job_running_maps_to_idle(self, adapter_pair):
        """Bool flags job_running=False must map to IDLE."""
        adapter, _backend = adapter_pair
        adapter._on_rpa_status(
            {
                "MACHINE_STATUS_JOB_RUNNING": False,
                "MACHINE_STATUS_PAUSED": False,
            }
        )
        assert adapter.state.status == DeviceStatus.IDLE

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_empty_status_dict_preserves_idle(self, adapter_pair):
        """A status event with no bool flags means no change → IDLE."""
        adapter, _backend = adapter_pair
        adapter._on_rpa_status({})
        assert adapter.state.status == DeviceStatus.IDLE

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_bad_type_machinery_status_preserves_idle(
        self, adapter_pair
    ):
        """A non-bool MACHINE_STATUS means no change → IDLE."""
        adapter, _backend = adapter_pair
        adapter._on_rpa_status({"MACHINE_STATUS": "bad"})
        assert adapter.state.status == DeviceStatus.IDLE

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_tuple_with_none_int_preserves_idle(self, adapter_pair):
        """A MACHINE_STATUS tuple without bool flags means no change → IDLE."""
        adapter, _backend = adapter_pair
        adapter._on_rpa_status({"MACHINE_STATUS": (None, "x")})
        assert adapter.state.status == DeviceStatus.IDLE

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_status_emits_only_on_change(self, adapter_pair):
        """Repeated identical status values must not re-emit."""
        adapter, _backend = adapter_pair
        state_mock = Mock()
        adapter.state_changed.send = state_mock
        adapter._on_rpa_status(
            {
                "MACHINE_STATUS_JOB_RUNNING": True,
                "MACHINE_STATUS_PAUSED": False,
            }
        )
        state_mock.assert_called_once()
        state_mock.reset_mock()
        adapter._on_rpa_status(
            {
                "MACHINE_STATUS_JOB_RUNNING": True,
                "MACHINE_STATUS_PAUSED": False,
            }
        )
        state_mock.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_status_change_creates_new_state_object(self, adapter_pair):
        """Status changes must emit a new DeviceState, not mutate in-place."""
        adapter, _backend = adapter_pair
        adapter._on_rpa_status(
            {
                "MACHINE_STATUS_JOB_RUNNING": True,
                "MACHINE_STATUS_PAUSED": False,
            }
        )
        first_state = adapter.state
        received = []

        def _record_state(sender, state):
            received.append(state)

        adapter.state_changed.connect(_record_state)
        adapter._on_rpa_status(
            {
                "MACHINE_STATUS_JOB_RUNNING": False,
                "MACHINE_STATUS_PAUSED": False,
            }
        )
        assert adapter.state.status == DeviceStatus.IDLE
        assert adapter.state is not first_state
        assert received[0] is adapter.state

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_partial_status_flags_are_maintained(self, adapter_pair):
        """Absent bool flags must preserve state across partial events."""
        adapter, _backend = adapter_pair
        adapter._on_rpa_status({"MACHINE_STATUS_JOB_RUNNING": True})
        assert adapter.state.status == DeviceStatus.RUN
        adapter._on_rpa_status({"MACHINE_STATUS_PAUSED": True})
        assert adapter.state.status == DeviceStatus.HOLD
        adapter._on_rpa_status({"MACHINE_STATUS_PAUSED": False})
        assert adapter.state.status == DeviceStatus.RUN

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_disconnect_resets_machine_status_flags(self, adapter_pair):
        """Disconnect must reset flags so stale state cannot leak."""
        adapter, _backend = adapter_pair
        adapter._set_connected(True, "connected")
        adapter._on_rpa_status({"MACHINE_STATUS_JOB_RUNNING": True})
        assert adapter.state.status == DeviceStatus.RUN
        adapter._set_connected(False, "disconnected")
        assert adapter.state.status == DeviceStatus.UNKNOWN
        adapter._set_connected(True, "reconnected")
        assert adapter.state.status == DeviceStatus.IDLE
        adapter._on_rpa_status({})
        assert adapter.state.status == DeviceStatus.IDLE

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_controller_info_events_are_logged(
        self, adapter_pair, caplog
    ):
        """CARD_ID and BED_SIZE_* events must log separately at info level."""
        caplog.set_level(logging.INFO, logger=rpa_adapter.logger.name)
        adapter, _backend = adapter_pair
        adapter._on_rpa_status(
            {
                "CARD_ID": (12345, "12345"),
                "BED_SIZE_X": (900.0, "900"),
                "BED_SIZE_Y": (600.0, "600"),
            }
        )
        info_records = [r for r in caplog.records if r.levelno == logging.INFO]
        assert len(info_records) == 2
        messages = [r.message for r in info_records]
        assert any("CARD_ID=0x00003039:12345" in m for m in messages)
        assert any(
            "RPA controller info" in m
            and "bed_size_x=900.0" in m
            and "bed_size_y=600.0" in m
            for m in messages
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_mainboard_version_event_is_logged(
        self, adapter_pair, caplog
    ):
        """A MAINBOARD_VERSION event must log the decoded version string."""
        caplog.set_level(logging.INFO, logger=rpa_adapter.logger.name)
        adapter, _backend = adapter_pair
        adapter._on_rpa_status(
            {"MAINBOARD_VERSION": (22155418420, "RDC6442S")}
        )
        info_records = [r for r in caplog.records if r.levelno == logging.INFO]
        assert len(info_records) == 1
        assert "RPA controller info: mainboard_version=RDC6442S" in (
            info_records[0].message
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_machine_features_event_is_logged(
        self, adapter_pair, caplog
    ):
        """A MACHINE_FEATURES event must log the decoded feature string."""
        caplog.set_level(logging.INFO, logger=rpa_adapter.logger.name)
        adapter, _backend = adapter_pair
        features = "MFeat:Focus, Z Return to Docking, Air Assist Mode: Mode 0"
        adapter._on_rpa_status({"MACHINE_FEATURES": (9, features)})
        info_records = [r for r in caplog.records if r.levelno == logging.INFO]
        assert len(info_records) == 1
        assert (
            f"RPA controller info: machine_features={features}"
            in info_records[0].message
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_capability_fields_accept_list_encoding(
        self, adapter_pair, caplog
    ):
        """RPC mode may deliver the field tuple as a list."""
        caplog.set_level(logging.INFO, logger=rpa_adapter.logger.name)
        adapter, _backend = adapter_pair
        adapter._on_rpa_status(
            {
                "MAINBOARD_VERSION": [22155418420, "RDC6442S"],
                "MACHINE_FEATURES": [9, "MFeat:Focus"],
            }
        )
        messages = [
            r.message for r in caplog.records if r.levelno == logging.INFO
        ]
        assert any("mainboard_version=RDC6442S" in m for m in messages)
        assert any("machine_features=MFeat:Focus" in m for m in messages)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_position_event_does_not_log_controller_info(
        self, adapter_pair, caplog
    ):
        """A position-only event must not log controller info."""
        caplog.set_level(logging.INFO, logger=rpa_adapter.logger.name)
        adapter, _backend = adapter_pair
        adapter._on_rpa_status(
            {
                "POSITION_X": (123.456, "X"),
                "POSITION_Y": (45.678, "Y"),
                "POSITION_Z": (7.89, "Z"),
            }
        )
        assert not any(
            "RPA controller info" in r.message or "CARD_ID=" in r.message
            for r in caplog.records
        )


class TestSetHoldStatusTransitions:
    """set_hold must update DeviceStatus and emit only on change."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_pause_does_not_reemit_if_already_hold(self, adapter_pair):
        """Calling set_hold(True) when already HOLD must not re-emit."""
        adapter, backend = adapter_pair
        adapter.state = replace(adapter.state, status=DeviceStatus.HOLD)
        state_mock = Mock()
        adapter.state_changed.send = state_mock
        await adapter.set_hold(True)
        backend.pause.assert_called_once()
        state_mock.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_resume_does_not_reemit_if_already_run(self, adapter_pair):
        """Calling set_hold(False) when already RUN must not re-emit."""
        adapter, backend = adapter_pair
        adapter.state = replace(adapter.state, status=DeviceStatus.RUN)
        adapter._machine_paused = False
        adapter._machine_job_running = True
        state_mock = Mock()
        adapter.state_changed.send = state_mock
        await adapter.set_hold(False)
        backend.resume.assert_called_once()
        state_mock.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_pause_emits_new_state_object(self, adapter_pair):
        """set_hold(True) from RUN must emit a new DeviceState object."""
        adapter, _backend = adapter_pair
        adapter.state = replace(adapter.state, status=DeviceStatus.RUN)
        old_state = adapter.state
        received = []

        def _record_state(sender, state):
            received.append(state)

        adapter.state_changed.connect(_record_state)
        await adapter.set_hold(True)
        assert adapter.state.status == DeviceStatus.HOLD
        assert adapter.state is not old_state
        assert received[0] is adapter.state

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_resume_emits_new_state_object(self, adapter_pair):
        """set_hold(False) from HOLD must emit a new DeviceState object."""
        adapter, _backend = adapter_pair
        adapter.state = replace(adapter.state, status=DeviceStatus.HOLD)
        adapter._machine_paused = True
        adapter._machine_job_running = True
        old_state = adapter.state
        received = []

        def _record_state(sender, state):
            received.append(state)

        adapter.state_changed.connect(_record_state)
        await adapter.set_hold(False)
        assert adapter.state.status == DeviceStatus.RUN
        assert adapter.state is not old_state
        assert received[0] is adapter.state

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_set_hold_pause_survives_partial_status_event(
        self, adapter_pair
    ):
        """Pause must survive a partial status event that omits PAUSED."""
        adapter, _backend = adapter_pair
        adapter._on_rpa_status({"MACHINE_STATUS_JOB_RUNNING": True})
        assert adapter.state.status == DeviceStatus.RUN
        await adapter.set_hold(True)
        assert adapter.state.status == DeviceStatus.HOLD
        adapter._on_rpa_status({"MACHINE_STATUS_MOVING": True})
        assert adapter.state.status == DeviceStatus.HOLD


class TestReconnectListenerHygiene:
    """Reconnect must unregister-before-register to avoid double-fires."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_reconnect_does_not_double_register(self, adapter_pair):
        """Two connect cycles must keep one listener per event type."""
        adapter, backend = adapter_pair
        registries = {"status": [], "error": [], "reply": []}

        def _register(kind):
            def register(callback):
                registries[kind].append(callback)

            return register

        def _unregister(kind):
            def unregister(callback):
                if callback in registries[kind]:
                    registries[kind].remove(callback)

            return unregister

        for kind in registries:
            getattr(
                backend, f"register_{kind}_listener"
            ).side_effect = _register(kind)
            getattr(
                backend, f"unregister_{kind}_listener"
            ).side_effect = _unregister(kind)

        await _run_connect_cycle(
            adapter, lambda: len(registries["status"]) == 1
        )
        assert len(registries["status"]) == 1
        assert len(registries["error"]) == 1
        assert len(registries["reply"]) == 1

        await _run_connect_cycle(
            adapter,
            lambda: backend.register_status_listener.call_count == 2,
        )
        assert len(registries["status"]) == 1
        assert len(registries["error"]) == 1
        assert len(registries["reply"]) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_reconnect_unregisters_stored_refs_before_registering(
        self, adapter_pair
    ):
        """Each register must be preceded by an unregister of the same ref."""
        adapter, backend = adapter_pair
        await _run_connect_cycle(
            adapter, lambda: backend.register_status_listener.called
        )
        await _run_connect_cycle(
            adapter,
            lambda: backend.register_status_listener.call_count == 2,
        )

        for entry in backend.unregister_status_listener.call_args_list:
            assert entry.args[0] == adapter._on_rpa_status
        for entry in backend.unregister_error_listener.call_args_list:
            assert entry.args[0] == adapter._on_rpa_error
        for entry in backend.unregister_reply_listener.call_args_list:
            assert entry.args[0] == adapter._on_rpa_reply

        unreg_indices = [
            index
            for index, entry in enumerate(backend.method_calls)
            if entry[0] == "unregister_status_listener"
        ]
        reg_indices = [
            index
            for index, entry in enumerate(backend.method_calls)
            if entry[0] == "register_status_listener"
        ]
        assert len(unreg_indices) == len(reg_indices) == 2
        for unreg_index, reg_index in zip(unreg_indices, reg_indices):
            assert unreg_index < reg_index


class TestStringStatusEvents:
    """String status events drive adapter connection state and signals."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_status_connected_transitions_state(self, adapter_pair):
        """'CONNECTED' marks the adapter connected and IDLE."""
        adapter, _backend = adapter_pair
        connection_mock = Mock()
        state_mock = Mock()
        adapter.connection_status_changed.send = connection_mock
        adapter.state_changed.send = state_mock
        adapter._on_rpa_status("CONNECTED")
        assert adapter._is_connected is True
        assert adapter.state.status == DeviceStatus.IDLE
        connection_mock.assert_called_once()
        assert connection_mock.call_args.kwargs["status"] == (
            TransportStatus.CONNECTED
        )
        state_mock.assert_called_once()
        assert state_mock.call_args.kwargs["state"].status == (
            DeviceStatus.IDLE
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_status_disconnected_transitions_state(self, adapter_pair):
        """'DISCONNECTED' marks the adapter disconnected and UNKNOWN."""
        adapter, _backend = adapter_pair
        connection_mock = Mock()
        state_mock = Mock()
        adapter.connection_status_changed.send = connection_mock
        adapter.state_changed.send = state_mock
        adapter._on_rpa_status("CONNECTED")
        connection_mock.reset_mock()
        state_mock.reset_mock()
        adapter._on_rpa_status("DISCONNECTED")
        assert adapter._is_connected is False
        assert adapter.state.status == DeviceStatus.UNKNOWN
        connection_mock.assert_called_once()
        assert connection_mock.call_args.kwargs["status"] == (
            TransportStatus.DISCONNECTED
        )
        state_mock.assert_called_once()
        assert state_mock.call_args.kwargs["state"].status == (
            DeviceStatus.UNKNOWN
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_status_terminated_transitions_state(self, adapter_pair):
        """'TERMINATED' marks the adapter disconnected and UNKNOWN."""
        adapter, _backend = adapter_pair
        connection_mock = Mock()
        state_mock = Mock()
        adapter.connection_status_changed.send = connection_mock
        adapter.state_changed.send = state_mock
        adapter._on_rpa_status("CONNECTED")
        connection_mock.reset_mock()
        state_mock.reset_mock()
        adapter._on_rpa_status("TERMINATED")
        assert adapter._is_connected is False
        assert adapter.state.status == DeviceStatus.UNKNOWN
        connection_mock.assert_called_once()
        assert connection_mock.call_args.kwargs["status"] == (
            TransportStatus.DISCONNECTED
        )
        state_mock.assert_called_once()
        assert state_mock.call_args.kwargs["state"].status == (
            DeviceStatus.UNKNOWN
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_status_redundant_events_are_inert(
        self, adapter_pair, caplog
    ):
        """Repeated CONNECTED/DISCONNECTED events without a state
        transition must not re-emit signals or log."""
        caplog.set_level(
            logging.INFO,
            logger="rayforge.machine.driver.ruidarpa.rpa_adapter",
        )
        adapter, _backend = adapter_pair
        connection_mock = Mock()
        state_mock = Mock()
        adapter.connection_status_changed.send = connection_mock
        adapter.state_changed.send = state_mock
        # Already connected: redundant CONNECTED is inert.
        adapter._on_rpa_status("CONNECTED")
        assert caplog.text.count("RPA connected") == 1
        connection_mock.reset_mock()
        state_mock.reset_mock()
        adapter._on_rpa_status("CONNECTED")
        connection_mock.assert_not_called()
        state_mock.assert_not_called()
        # Now disconnect, then send redundant DISCONNECTED/TERMINATED.
        adapter._on_rpa_status("DISCONNECTED")
        assert caplog.text.count("RPA disconnected") == 1
        connection_mock.reset_mock()
        state_mock.reset_mock()
        adapter._on_rpa_status("DISCONNECTED")
        connection_mock.assert_not_called()
        state_mock.assert_not_called()
        adapter._on_rpa_status("TERMINATED")
        connection_mock.assert_not_called()
        state_mock.assert_not_called()
        assert caplog.text.count("RPA connected") == 1
        assert caplog.text.count("RPA disconnected") == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_status_late_event_inert_after_shutdown(self, adapter_pair):
        """After shutdown, late status events must be inert."""
        adapter, _backend = adapter_pair
        connection_mock = Mock()
        state_mock = Mock()
        adapter.connection_status_changed.send = connection_mock
        adapter.state_changed.send = state_mock
        adapter._shutting_down = True
        adapter._on_rpa_status("CONNECTED")
        assert adapter._is_connected is False
        assert adapter.state.status == DeviceStatus.UNKNOWN
        connection_mock.assert_not_called()
        state_mock.assert_not_called()


class TestConnectFailureBackoff:
    """A failed start drives the stop-cleanup path; the adapter survives."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_start_false_runs_stop_cleanup_and_survives(
        self, adapter_pair
    ):
        """start()==False must run _stop_backend cleanup, not raise out."""
        adapter, backend = adapter_pair
        backend.start.return_value = False
        await _run_connect_cycle(adapter, lambda: backend.stop.called)
        assert backend.stop.called
        assert adapter._is_connected is False
        if adapter._tui_mode:
            assert adapter._backend is None
        else:
            assert adapter._backend is backend


class TestConnectClearsServerHeadTail:
    """Connect-time head/tail neutralization is TUI-mode only."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_rpc_connect_clears_server_head_tail(self, adapter_pair):
        """TUI connect must clear the server driver's head/tail scripts."""
        adapter, client = adapter_pair
        await _run_connect_cycle(
            adapter, lambda: client.set_tail_script.called
        )
        client.set_head_script.assert_any_call([])
        client.set_tail_script.assert_any_call([])

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_direct_connect_clears_wrapped_head_tail(self, adapter_pair):
        """Direct connect must clear the wrapped driver's head/tail scripts."""
        adapter, backend = adapter_pair
        await _run_connect_cycle(adapter, lambda: adapter._is_connected)
        backend.gluescript.set_head_script.assert_any_call([])
        backend.gluescript.set_tail_script.assert_any_call([])


class TestVersionLogging:
    """The ruida-pa version is logged once at connect time."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_connection_logs_ruidapa_version(self, adapter_pair, caplog):
        """A successful connect must log the serving ruida-pa version."""
        caplog.set_level(logging.INFO, logger=rpa_adapter.logger.name)
        adapter, backend = adapter_pair
        await _run_connect_cycle(adapter, lambda: adapter._is_connected)

        assert "RPA controller info: ruidapa_version=0.22.0" in caplog.text
        backend.get_version.assert_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_tui_version_mismatch_warns(self, adapter_pair, caplog):
        """A TUI server/client mismatch must log a one-time warning."""
        caplog.set_level(logging.WARNING, logger=rpa_adapter.logger.name)
        adapter, backend = adapter_pair
        backend.version_mismatch = True
        await _run_connect_cycle(adapter, lambda: adapter._is_connected)

        assert "version mismatch" in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair",
        [DIRECT_MODE, RPC_MODE],
        ids=["direct", "rpc"],
        indirect=True,
    )
    async def test_connection_info_not_logged_when_disconnected(
        self, adapter_pair, caplog
    ):
        """A failed connect must not log the ruida-pa version."""
        caplog.set_level(logging.INFO, logger=rpa_adapter.logger.name)
        adapter, backend = adapter_pair
        backend.start.return_value = False
        await _run_connect_cycle(adapter, lambda: backend.stop.called)

        assert "ruidapa_version=" not in caplog.text


class TestHealthPoll:
    """Poll health per mode: both modes read backend ``is_connected``."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [RPC_MODE], ids=["rpc"], indirect=True
    )
    async def test_rpc_controller_down_reconnects(
        self, adapter_pair, monkeypatch
    ):
        """A controller going quiet must poll quietly, never recreate."""
        adapter, backend = adapter_pair
        is_connected_mock = PropertyMock(return_value=False)
        monkeypatch.setattr(
            type(backend), "is_connected", is_connected_mock, raising=False
        )
        monkeypatch.setattr(RuidaRPAAdapter, "CONNECTION_POLL_INTERVAL", 0.01)
        monkeypatch.setattr(RuidaRPAAdapter, "RECONNECT_BASE_DELAY", 0.01)

        adapter._keep_running = True
        await adapter._connect_implementation()
        try:
            await _wait_until(lambda: is_connected_mock.call_count >= 2)
            assert backend.start.call_count == 1
            assert adapter._backend is backend
            backend.close.assert_not_called()
            backend.stop.assert_not_called()
        finally:
            adapter._keep_running = False
            task = adapter._connection_task
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_direct_controller_down_reconnects(
        self, adapter_pair, monkeypatch
    ):
        """A direct-mode controller going down must poll quietly."""
        adapter, backend = adapter_pair
        is_connected_mock = PropertyMock(return_value=False)
        monkeypatch.setattr(
            type(backend), "is_connected", is_connected_mock, raising=False
        )
        monkeypatch.setattr(RuidaRPAAdapter, "CONNECTION_POLL_INTERVAL", 0.01)
        monkeypatch.setattr(RuidaRPAAdapter, "RECONNECT_BASE_DELAY", 0.01)

        adapter._keep_running = True
        await adapter._connect_implementation()
        try:
            await _wait_until(lambda: is_connected_mock.call_count >= 2)
            assert backend.start.call_count == 1
            assert adapter._backend is backend
        finally:
            adapter._keep_running = False
            task = adapter._connection_task
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "adapter_pair", [DIRECT_MODE], ids=["direct"], indirect=True
    )
    async def test_direct_exception_reuses_backend(
        self, adapter_pair, monkeypatch, caplog
    ):
        """A direct-mode transport exception must warn once and reuse the
        backend (never recreate)."""
        adapter, backend = adapter_pair
        caplog.set_level(
            logging.INFO,
            logger="rayforge.machine.driver.ruidarpa.rpa_adapter",
        )
        # The same backend raises twice: on the first poll read and again
        # after the second start(). The _stop_backend() reads in between
        # (direct mode checks driver.is_connected to decide whether to
        # unregister listeners) must return False quietly.
        is_connected_mock = PropertyMock(
            side_effect=chain(
                [RuntimeError("transport dead")],
                [False],
                [False],
                [RuntimeError("transport dead")],
                repeat(False),
            )
        )
        monkeypatch.setattr(
            type(backend), "is_connected", is_connected_mock, raising=False
        )
        monkeypatch.setattr(RuidaRPAAdapter, "CONNECTION_POLL_INTERVAL", 0.01)
        monkeypatch.setattr(RuidaRPAAdapter, "RECONNECT_BASE_DELAY", 0.01)

        adapter._keep_running = True
        await adapter._connect_implementation()
        try:
            await _wait_until(lambda: backend.start.call_count >= 3)
            assert adapter._backend is backend
            assert caplog.text.count("RPA reconnect attempt failed") == 1
        finally:
            adapter._keep_running = False
            task = adapter._connection_task
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task


class TestRpcSingleInstanceReuse:
    """The TUI RPC backend is a single reused instance across retries."""

    @pytest.mark.asyncio
    async def test_rpc_reuses_single_instance_across_retries(
        self, isolated_context, isolated_machine, monkeypatch
    ):
        """Machine-off polling must reuse one backend, never recreate it."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        adapter.setup(udp_host="127.0.0.1", tui=True)
        backend = Mock(spec=RpcRdDriver)
        backend.start.return_value = True
        is_connected_mock = PropertyMock(return_value=False)
        monkeypatch.setattr(
            type(backend), "is_connected", is_connected_mock, raising=False
        )
        constructor = Mock(return_value=backend)
        monkeypatch.setattr(rpa_adapter, "RpcRdDriver", constructor)
        monkeypatch.setattr(RuidaRPAAdapter, "CONNECTION_POLL_INTERVAL", 0.01)
        monkeypatch.setattr(RuidaRPAAdapter, "RECONNECT_BASE_DELAY", 0.01)

        adapter._keep_running = True
        await adapter._connect_implementation()
        try:
            await _wait_until(lambda: is_connected_mock.call_count >= 3)
            assert constructor.call_count == 1
            assert backend.start.call_count == 1
            assert adapter._backend is backend
        finally:
            adapter._keep_running = False
            task = adapter._connection_task
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    async def test_rpc_registers_listeners_once(
        self, isolated_context, isolated_machine, monkeypatch
    ):
        """Listeners must register once across machine-off polling."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        adapter.setup(udp_host="127.0.0.1", tui=True)
        backend = Mock(spec=RpcRdDriver)
        backend.start.return_value = True
        is_connected_mock = PropertyMock(return_value=False)
        monkeypatch.setattr(
            type(backend), "is_connected", is_connected_mock, raising=False
        )
        constructor = Mock(return_value=backend)
        monkeypatch.setattr(rpa_adapter, "RpcRdDriver", constructor)
        monkeypatch.setattr(RuidaRPAAdapter, "CONNECTION_POLL_INTERVAL", 0.01)
        monkeypatch.setattr(RuidaRPAAdapter, "RECONNECT_BASE_DELAY", 0.01)

        adapter._keep_running = True
        await adapter._connect_implementation()
        try:
            await _wait_until(lambda: is_connected_mock.call_count >= 3)
            assert backend.register_status_listener.call_count == 1
            assert backend.register_error_listener.call_count == 1
            assert backend.register_reply_listener.call_count == 1
        finally:
            adapter._keep_running = False
            task = adapter._connection_task
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    async def test_rpc_recreates_backend_on_exception(
        self, isolated_context, isolated_machine, monkeypatch
    ):
        """A transport exception must recreate the backend; machine-off must
        not."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        adapter.setup(udp_host="127.0.0.1", tui=True)
        backends = []

        def make_backend(**kwargs):
            b = Mock(spec=RpcRdDriver)
            b.start.return_value = True
            if not backends:
                # First backend: machine off, then the server dies — the
                # poll read raises, forcing a recreate.
                monkeypatch.setattr(
                    type(b),
                    "is_connected",
                    PropertyMock(
                        side_effect=chain(
                            [False, False, RuntimeError("server down")],
                            repeat(False),
                        )
                    ),
                    raising=False,
                )
            else:
                # Subsequent backends: machine off, poll quietly.
                monkeypatch.setattr(
                    type(b),
                    "is_connected",
                    PropertyMock(return_value=False),
                    raising=False,
                )
            backends.append(b)
            return b

        constructor = Mock(side_effect=make_backend)
        monkeypatch.setattr(rpa_adapter, "RpcRdDriver", constructor)
        monkeypatch.setattr(RuidaRPAAdapter, "CONNECTION_POLL_INTERVAL", 0.01)
        monkeypatch.setattr(RuidaRPAAdapter, "RECONNECT_BASE_DELAY", 0.01)

        adapter._keep_running = True
        await adapter._connect_implementation()
        try:
            await _wait_until(lambda: constructor.call_count >= 2)
            assert constructor.call_count == 2
        finally:
            adapter._keep_running = False
            task = adapter._connection_task
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await adapter.cleanup()
        await isolated_machine.shutdown()


class TestRpcEmitOnceLogging:
    """Connection-state log messages fire only on state transitions."""

    @staticmethod
    def _make_adapter(
        isolated_context, isolated_machine, monkeypatch, factory
    ):
        """Build a TUI adapter whose backend comes from ``factory``."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        adapter.setup(udp_host="127.0.0.1", tui=True)
        constructor = Mock(side_effect=factory)
        monkeypatch.setattr(rpa_adapter, "RpcRdDriver", constructor)
        monkeypatch.setattr(RuidaRPAAdapter, "CONNECTION_POLL_INTERVAL", 0.01)
        monkeypatch.setattr(RuidaRPAAdapter, "RECONNECT_BASE_DELAY", 0.01)
        return adapter, constructor

    @pytest.mark.asyncio
    async def test_rpc_machine_off_is_quiet(
        self, isolated_context, isolated_machine, monkeypatch, caplog
    ):
        """Machine off must poll quietly with no connect/lost messages."""
        caplog.set_level(
            logging.INFO,
            logger="rayforge.machine.driver.ruidarpa.rpa_adapter",
        )
        backend = Mock(spec=RpcRdDriver)
        backend.start.return_value = True
        is_connected_mock = PropertyMock(return_value=False)
        monkeypatch.setattr(
            type(backend), "is_connected", is_connected_mock, raising=False
        )
        adapter, _constructor = self._make_adapter(
            isolated_context,
            isolated_machine,
            monkeypatch,
            lambda **kw: backend,
        )
        adapter._keep_running = True
        await adapter._connect_implementation()
        try:
            await _wait_until(lambda: is_connected_mock.call_count >= 3)
            assert "Connected to Ruida controller via RPA" not in caplog.text
            assert "RPA connection lost" not in caplog.text
        finally:
            adapter._keep_running = False
            task = adapter._connection_task
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    async def test_rpc_connected_logged_once(
        self, isolated_context, isolated_machine, monkeypatch, caplog
    ):
        """'Connected' must log once on the first is_connected True."""
        caplog.set_level(
            logging.INFO,
            logger="rayforge.machine.driver.ruidarpa.rpa_adapter",
        )
        backend = Mock(spec=RpcRdDriver)
        backend.start.return_value = True
        is_connected_mock = PropertyMock(
            side_effect=chain([False, False, True], repeat(True))
        )
        monkeypatch.setattr(
            type(backend), "is_connected", is_connected_mock, raising=False
        )
        adapter, _constructor = self._make_adapter(
            isolated_context,
            isolated_machine,
            monkeypatch,
            lambda **kw: backend,
        )
        adapter._keep_running = True
        await adapter._connect_implementation()
        try:
            await _wait_until(
                lambda: "Connected to Ruida controller via RPA" in caplog.text
            )
            # Let several more polls run so the count assertion cannot race
            # the next poll interval.
            await _wait_until(lambda: is_connected_mock.call_count >= 5)
            assert (
                caplog.text.count("Connected to Ruida controller via RPA") == 1
            )
            assert adapter._is_connected is True
            assert backend.start.call_count == 1
        finally:
            adapter._keep_running = False
            task = adapter._connection_task
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    async def test_rpc_connection_lost_logged_once(
        self, isolated_context, isolated_machine, monkeypatch, caplog
    ):
        """'RPA connection lost' must log once on the True->False edge."""
        caplog.set_level(
            logging.INFO,
            logger="rayforge.machine.driver.ruidarpa.rpa_adapter",
        )
        backend = Mock(spec=RpcRdDriver)
        backend.start.return_value = True
        is_connected_mock = PropertyMock(
            side_effect=chain([True, True, False], repeat(False))
        )
        monkeypatch.setattr(
            type(backend), "is_connected", is_connected_mock, raising=False
        )
        adapter, _constructor = self._make_adapter(
            isolated_context,
            isolated_machine,
            monkeypatch,
            lambda **kw: backend,
        )
        adapter._keep_running = True
        await adapter._connect_implementation()
        try:
            await _wait_until(lambda: "RPA connection lost" in caplog.text)
            # Let several more polls run so the count assertion cannot race
            # the next poll interval.
            await _wait_until(lambda: is_connected_mock.call_count >= 5)
            assert caplog.text.count("RPA connection lost") == 1
            assert adapter._is_connected is False
            assert adapter.state.status == DeviceStatus.UNKNOWN
        finally:
            adapter._keep_running = False
            task = adapter._connection_task
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    async def test_rpc_server_down_warned_once(
        self, isolated_context, isolated_machine, monkeypatch, caplog
    ):
        """A down server must warn 'unreachable' once, not per attempt."""
        caplog.set_level(
            logging.INFO,
            logger="rayforge.machine.driver.ruidarpa.rpa_adapter",
        )
        backends = []

        def make_backend(**kwargs):
            b = Mock(spec=RpcRdDriver)
            b.start.return_value = True
            if len(backends) < 2:
                # First two backends: server still down — the poll read
                # raises on each, forcing a recreate.
                monkeypatch.setattr(
                    type(b),
                    "is_connected",
                    PropertyMock(side_effect=RuntimeError("server down")),
                    raising=False,
                )
            else:
                # Third backend: server reachable, machine off.
                monkeypatch.setattr(
                    type(b),
                    "is_connected",
                    PropertyMock(return_value=False),
                    raising=False,
                )
            backends.append(b)
            return b

        adapter, constructor = self._make_adapter(
            isolated_context, isolated_machine, monkeypatch, make_backend
        )
        adapter._keep_running = True
        await adapter._connect_implementation()
        try:
            await _wait_until(lambda: constructor.call_count >= 3)
            assert caplog.text.count("RPA server unreachable") == 1
        finally:
            adapter._keep_running = False
            task = adapter._connection_task
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    async def test_rpc_server_reachable_logged_once_on_recovery(
        self, isolated_context, isolated_machine, monkeypatch, caplog
    ):
        """'RPA server reachable' fires once when the machine connects after
        an unreachable episode."""
        caplog.set_level(
            logging.INFO,
            logger="rayforge.machine.driver.ruidarpa.rpa_adapter",
        )
        backends = []

        def make_backend(**kwargs):
            b = Mock(spec=RpcRdDriver)
            b.start.return_value = True
            if not backends:
                # First backend: server down — the poll read raises.
                monkeypatch.setattr(
                    type(b),
                    "is_connected",
                    PropertyMock(side_effect=RuntimeError("server down")),
                    raising=False,
                )
            else:
                # Second backend: server back, machine off then on.
                monkeypatch.setattr(
                    type(b),
                    "is_connected",
                    PropertyMock(
                        side_effect=chain([False, True], repeat(True))
                    ),
                    raising=False,
                )
            backends.append(b)
            return b

        adapter, _constructor = self._make_adapter(
            isolated_context,
            isolated_machine,
            monkeypatch,
            make_backend,
        )
        adapter._keep_running = True
        await adapter._connect_implementation()
        try:
            await _wait_until(lambda: "RPA server reachable" in caplog.text)
            assert caplog.text.count("RPA server reachable") == 1
            assert caplog.text.count("RPA server unreachable") == 1
            assert adapter._is_connected is True
        finally:
            adapter._keep_running = False
            task = adapter._connection_task
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    async def test_rpc_poll_emits_connection_status_on_edges(
        self, isolated_context, isolated_machine, monkeypatch
    ):
        """The poll loop emits connection_status_changed on both edges."""
        backend = Mock(spec=RpcRdDriver)
        backend.start.return_value = True
        is_connected_mock = PropertyMock(
            side_effect=chain([False, False, True, True, False], repeat(False))
        )
        monkeypatch.setattr(
            type(backend), "is_connected", is_connected_mock, raising=False
        )
        adapter, _constructor = self._make_adapter(
            isolated_context,
            isolated_machine,
            monkeypatch,
            lambda **kw: backend,
        )
        adapter._keep_running = True
        await adapter._connect_implementation()
        connection_mock = Mock()
        adapter.connection_status_changed.send = connection_mock
        try:
            await _wait_until(
                lambda: any(
                    c.kwargs.get("status") == TransportStatus.DISCONNECTED
                    for c in connection_mock.call_args_list
                )
            )
            # Let several more polls run so the count assertions cannot race
            # the next poll interval.
            await _wait_until(lambda: is_connected_mock.call_count >= 7)
            assert (
                sum(
                    1
                    for c in connection_mock.call_args_list
                    if c.kwargs.get("status") == TransportStatus.CONNECTED
                )
                == 1
            )
            assert (
                sum(
                    1
                    for c in connection_mock.call_args_list
                    if c.kwargs.get("status") == TransportStatus.DISCONNECTED
                )
                == 1
            )
        finally:
            adapter._keep_running = False
            task = adapter._connection_task
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    async def test_rpc_poll_wins_edge_then_late_callback_is_inert(
        self, isolated_context, isolated_machine, monkeypatch
    ):
        """A late callback for an edge the poll loop already handled must be
        inert — exactly one emission per direction."""
        backend = Mock(spec=RpcRdDriver)
        backend.start.return_value = True
        is_connected_mock = PropertyMock(
            side_effect=chain(
                [False, False, True, True, True, True, False], repeat(False)
            )
        )
        monkeypatch.setattr(
            type(backend), "is_connected", is_connected_mock, raising=False
        )
        adapter, _constructor = self._make_adapter(
            isolated_context,
            isolated_machine,
            monkeypatch,
            lambda **kw: backend,
        )
        connection_mock = Mock()
        state_mock = Mock()
        adapter.connection_status_changed.send = connection_mock
        adapter.state_changed.send = state_mock
        adapter._keep_running = True
        await adapter._connect_implementation()

        def connected_count():
            return sum(
                1
                for c in connection_mock.call_args_list
                if c.kwargs.get("status") == TransportStatus.CONNECTED
            )

        def disconnected_count():
            return sum(
                1
                for c in connection_mock.call_args_list
                if c.kwargs.get("status") == TransportStatus.DISCONNECTED
            )

        try:
            # The poll loop wins the False->True edge first.
            await _wait_until(
                lambda: (
                    adapter._is_connected is True and connected_count() == 1
                )
            )
            # A late CONNECTED callback for the same edge must be inert.
            adapter._on_rpa_status("CONNECTED")
            assert adapter._is_connected is True
            assert connected_count() == 1
            # The poll loop wins the True->False edge next.
            await _wait_until(
                lambda: (
                    adapter._is_connected is False
                    and disconnected_count() == 1
                )
            )
            # A late DISCONNECTED callback must be inert too.
            adapter._on_rpa_status("DISCONNECTED")
            assert adapter._is_connected is False
            assert disconnected_count() == 1
            assert connected_count() == 1
        finally:
            adapter._keep_running = False
            task = adapter._connection_task
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await adapter.cleanup()
        await isolated_machine.shutdown()


class TestRpcTimeoutSetup:
    """The setup 'timeout' var drives the RPyC sync request timeout."""

    def test_timeout_var_present_with_driver_defaults(
        self, isolated_context, isolated_machine
    ):
        """get_setup_vars must expose a timeout var with driver defaults."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        varset = adapter.get_setup_vars()
        timeout_var = varset.get("timeout")
        assert timeout_var is not None
        assert isinstance(timeout_var, FloatVar)
        assert timeout_var.default == DEFAULT_RPC_TIMEOUT_S
        assert timeout_var.min_val == 1.0
        assert timeout_var.digits == 1
        assert timeout_var.visible_when is not None
        assert timeout_var.visible_when({"tui": True}) is True
        assert timeout_var.visible_when({"tui": False}) is False

    @pytest.mark.asyncio
    async def test_setup_tui_stores_timeout_without_constructing_backend(
        self, isolated_context, isolated_machine
    ):
        """setup(tui=True, timeout=42.0) must store the timeout and leave the
        backend unconstructed (RpcRdDriver self-connects per attempt)."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)

        adapter.setup(tui=True, timeout=42.0)

        assert adapter._rpc_timeout == 42.0
        assert adapter._backend is None

        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    async def test_setup_tui_omits_timeout_uses_driver_default(
        self, isolated_context, isolated_machine
    ):
        """setup(tui=True) without timeout must use DEFAULT_RPC_TIMEOUT_S."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)

        adapter.setup(tui=True)

        assert adapter._rpc_timeout == DEFAULT_RPC_TIMEOUT_S
        assert adapter._backend is None

        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.parametrize(
        "value, match",
        [
            (0, "positive"),
            (float("nan"), "positive"),
            (float("inf"), "positive"),
            ("abc", "number"),
            (None, "number"),
        ],
    )
    def test_invalid_timeout_raises_driver_setup_error(
        self, isolated_context, isolated_machine, value, match
    ):
        """Non-numeric or non-positive timeouts must fail loudly."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        with pytest.raises(DriverSetupError, match=match):
            adapter._setup_implementation(tui=True, timeout=value)


class TestSetupVars:
    """The setup 'usb_device' var is an optional SerialPortVar and
    'magic_number' carries the standard default."""

    def test_usb_device_var_is_serial_port_var(
        self, isolated_context, isolated_machine
    ):
        """get_setup_vars must expose usb_device as a SerialPortVar."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        varset = adapter.get_setup_vars()
        usb_var = varset.get("usb_device")
        assert usb_var is not None
        assert isinstance(usb_var, SerialPortVar)
        assert usb_var.optional is True

    def test_magic_number_var_defaults_to_standard_0x88(
        self, isolated_context, isolated_machine
    ):
        """magic_number must be prefilled with the standard 0x88."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        varset = adapter.get_setup_vars()
        magic_var = varset.get("magic_number")
        assert magic_var is not None
        assert magic_var.default == "0x88"
        assert magic_var.optional is False

    def test_empty_usb_device_validates_ok(
        self, isolated_context, isolated_machine
    ):
        """UDP-only mode: an empty usb_device must validate."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        varset = adapter.get_setup_vars()
        varset.set_values({"udp_host": "192.168.1.10", "usb_device": None})
        varset.validate()

    def test_device_path_validates_ok(
        self, isolated_context, isolated_machine
    ):
        """A device path value must validate."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        varset = adapter.get_setup_vars()
        varset.set_values(
            {"udp_host": "192.168.1.10", "usb_device": "/dev/ttyUSB0"}
        )
        varset.validate()

    def test_vidpid_validates_ok(self, isolated_context, isolated_machine):
        """A VID:PID value must validate."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        varset = adapter.get_setup_vars()
        varset.set_values(
            {"udp_host": "192.168.1.10", "usb_device": "0403:6001"}
        )
        varset.validate()


class TestConnectionMode:
    """The 'connection' var selects network, USB, or auto fallback and
    drives endpoint visibility and requiredness."""

    def _setup_vars(self, isolated_context, isolated_machine):
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        return adapter.get_setup_vars()

    def test_connection_var_defaults_to_auto(
        self, isolated_context, isolated_machine
    ):
        """The connection var is a labeled choice defaulting to auto."""
        varset = self._setup_vars(isolated_context, isolated_machine)
        conn = varset.get("connection")
        assert isinstance(conn, LabeledChoiceVar)
        assert conn.default == CONNECTION_AUTO
        assert conn.get_value_for_display("Network") == CONNECTION_NETWORK

    def test_hostname_visible_in_network_and_auto(
        self, isolated_context, isolated_machine
    ):
        """The hostname field hides in USB mode."""
        varset = self._setup_vars(isolated_context, isolated_machine)
        host = varset.get("udp_host")
        assert host is not None
        assert host.is_visible({"connection": CONNECTION_AUTO}) is True
        assert host.is_visible({"connection": CONNECTION_NETWORK}) is True
        assert host.is_visible({"connection": CONNECTION_USB}) is False

    def test_usb_visible_in_usb_and_auto(
        self, isolated_context, isolated_machine
    ):
        """The USB field hides in network mode."""
        varset = self._setup_vars(isolated_context, isolated_machine)
        usb = varset.get("usb_device")
        assert usb is not None
        assert usb.is_visible({"connection": CONNECTION_AUTO}) is True
        assert usb.is_visible({"connection": CONNECTION_USB}) is True
        assert usb.is_visible({"connection": CONNECTION_NETWORK}) is False

    def test_usb_required_only_in_usb_mode(
        self, isolated_context, isolated_machine
    ):
        """A USB device is only mandatory when USB mode is selected."""
        varset = self._setup_vars(isolated_context, isolated_machine)
        usb = varset.get("usb_device")
        assert usb is not None
        assert usb.is_required({"connection": CONNECTION_USB}) is True
        assert usb.is_required({"connection": CONNECTION_AUTO}) is False
        assert usb.is_required({"connection": CONNECTION_NETWORK}) is False

    @pytest.mark.asyncio
    async def test_setup_network_mode_drops_usb(
        self, isolated_context, isolated_machine
    ):
        """Network mode must strip a stale USB device from the config."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        adapter.setup(
            connection=CONNECTION_NETWORK,
            udp_host="192.168.1.10",
            usb_device="/dev/ttyUSB0",
        )
        assert adapter._config.get("usb_device") is None
        assert adapter._config.get("udp_host") == "192.168.1.10"
        assert adapter.resource_uri == "ruidarpa://192.168.1.10"
        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    async def test_setup_usb_mode_drops_host(
        self, isolated_context, isolated_machine
    ):
        """USB mode must strip a stale hostname from the config."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        adapter.setup(
            connection=CONNECTION_USB,
            udp_host="192.168.1.10",
            usb_device="/dev/ttyUSB0",
        )
        assert adapter._config.get("udp_host") is None
        assert adapter._config.get("usb_device") == "/dev/ttyUSB0"
        assert adapter.resource_uri == "ruidarpa:///dev/ttyUSB0"
        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    async def test_setup_without_connection_keeps_both_endpoints(
        self, isolated_context, isolated_machine
    ):
        """No mode (legacy profiles) must behave exactly like auto."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        adapter.setup(udp_host="192.168.1.10", usb_device="/dev/ttyUSB0")
        assert adapter._config.get("udp_host") == "192.168.1.10"
        assert adapter._config.get("usb_device") == "/dev/ttyUSB0"
        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    async def test_update_settings_mode_change_requests_rebuild(
        self, isolated_context, isolated_machine
    ):
        """Changing the connection mode must request a rebuild."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        adapter.setup(udp_host="192.168.1.10")
        accepted = adapter.update_settings(
            connection=CONNECTION_USB, usb_device="/dev/ttyUSB0"
        )
        assert accepted is False
        assert adapter._config.get("udp_host") is None
        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    async def test_update_settings_same_mode_absorbs(
        self, isolated_context, isolated_machine
    ):
        """Non-endpoint changes keep the live adapter alive."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        adapter.setup(udp_host="192.168.1.10", timeout=1.0)
        accepted = adapter.update_settings(
            udp_host="192.168.1.10", timeout=9.5
        )
        assert accepted is True
        await adapter.cleanup()
        await isolated_machine.shutdown()


class TestTcpProtocolSetup:
    """The 'tcp_proto' var selects TCP over the network and resolves to
    the backend protocol argument."""

    def _setup_vars(self, isolated_context, isolated_machine):
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        return adapter.get_setup_vars()

    def test_tcp_proto_var_is_bool_defaulting_to_udp(
        self, isolated_context, isolated_machine
    ):
        """get_setup_vars must expose tcp_proto defaulting to False."""
        varset = self._setup_vars(isolated_context, isolated_machine)
        var = varset.get("tcp_proto")
        assert var is not None
        assert isinstance(var, BoolVar)
        assert var.default is False

    def test_tcp_proto_placed_immediately_after_connection(
        self, isolated_context, isolated_machine
    ):
        """tcp_proto must sit directly after the connection choice."""
        varset = self._setup_vars(isolated_context, isolated_machine)
        keys = [var.key for var in varset]
        assert keys.index("tcp_proto") == keys.index("connection") + 1

    def test_tcp_proto_visible_in_network_and_auto(
        self, isolated_context, isolated_machine
    ):
        """The TCP toggle hides in USB mode."""
        varset = self._setup_vars(isolated_context, isolated_machine)
        var = varset.get("tcp_proto")
        assert var is not None
        assert var.is_visible({"connection": CONNECTION_AUTO}) is True
        assert var.is_visible({"connection": CONNECTION_NETWORK}) is True
        assert var.is_visible({"connection": CONNECTION_USB}) is False

    def test_resolve_protocol_tcp_for_network_and_auto(self):
        """tcp_proto=True resolves to TCP in network and auto modes."""
        assert _resolve_protocol({"tcp_proto": True}) == PROTOCOL_TCP
        assert (
            _resolve_protocol(
                {
                    "tcp_proto": True,
                    "connection": CONNECTION_NETWORK,
                }
            )
            == PROTOCOL_TCP
        )
        assert (
            _resolve_protocol(
                {"tcp_proto": True, "connection": CONNECTION_AUTO}
            )
            == PROTOCOL_TCP
        )

    def test_resolve_protocol_udp_by_default(self):
        """Missing or disabled tcp_proto resolves to UDP."""
        assert _resolve_protocol({}) == PROTOCOL_UDP
        assert _resolve_protocol({"tcp_proto": False}) == PROTOCOL_UDP

    def test_resolve_protocol_udp_in_usb_mode(self):
        """USB mode has no network protocol, so tcp_proto is ignored."""
        assert (
            _resolve_protocol(
                {"tcp_proto": True, "connection": CONNECTION_USB}
            )
            == PROTOCOL_UDP
        )

    @pytest.mark.asyncio
    async def test_setup_stores_resolved_protocol(
        self, isolated_context, isolated_machine
    ):
        """setup() must resolve and store the protocol from tcp_proto."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        adapter.setup(udp_host="192.168.1.10", tcp_proto=True)
        assert adapter._protocol == PROTOCOL_TCP
        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    async def test_update_settings_tcp_proto_change_requests_rebuild(
        self, isolated_context, isolated_machine
    ):
        """Toggling tcp_proto must request a reconnect despite a same URI."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        adapter.setup(udp_host="192.168.1.10", timeout=1.0)
        old_uri = adapter.resource_uri

        accepted = adapter.update_settings(
            udp_host="192.168.1.10", timeout=1.0, tcp_proto=True
        )

        assert accepted is False
        assert adapter._protocol == PROTOCOL_TCP
        assert adapter.resource_uri == old_uri
        await adapter.cleanup()
        await isolated_machine.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tui_mode", [DIRECT_MODE, RPC_MODE], ids=["direct", "rpc"]
    )
    async def test_connection_loop_passes_protocol(
        self, isolated_context, isolated_machine, monkeypatch, tui_mode
    ):
        """The connect loop must forward the resolved protocol to start()."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        adapter.setup(udp_host="127.0.0.1", tui=tui_mode, tcp_proto=True)

        backend_cls = RpcRdDriver if tui_mode else RpaDirectDriver
        backend = Mock(spec=backend_cls)
        backend.start.return_value = True
        backend.is_connected = True
        if tui_mode:
            monkeypatch.setattr(
                rpa_adapter, "RpcRdDriver", lambda **kw: backend
            )
        adapter._backend = backend

        await _run_connect_cycle(adapter, lambda: backend.start.called)

        backend.start.assert_called_once_with(
            "127.0.0.1", None, None, PROTOCOL_TCP
        )

        await adapter.cleanup()
        await isolated_machine.shutdown()


class TestPrecheck:
    """precheck validates the endpoint for the selected mode."""

    def test_auto_requires_at_least_one_endpoint(self):
        """Without a mode, either endpoint satisfies the check."""
        with pytest.raises(DriverPrecheckError, match="At least one"):
            RuidaRPAAdapter.precheck()
        RuidaRPAAdapter.precheck(udp_host="192.168.1.10")
        RuidaRPAAdapter.precheck(usb_device="/dev/ttyUSB0")

    def test_network_mode_requires_hostname(self):
        """Network mode ignores the USB device."""
        with pytest.raises(DriverPrecheckError, match="Hostname"):
            RuidaRPAAdapter.precheck(
                connection=CONNECTION_NETWORK, usb_device="/dev/ttyUSB0"
            )
        RuidaRPAAdapter.precheck(
            connection=CONNECTION_NETWORK, udp_host="192.168.1.10"
        )

    def test_usb_mode_requires_device(self):
        """USB mode ignores the hostname."""
        with pytest.raises(DriverPrecheckError, match="USB device"):
            RuidaRPAAdapter.precheck(
                connection=CONNECTION_USB, udp_host="192.168.1.10"
            )
        RuidaRPAAdapter.precheck(
            connection=CONNECTION_USB, usb_device="/dev/ttyUSB0"
        )


class TestUpdateSettings:
    """update_settings absorbs non-endpoint changes into the live
    adapter and requests a rebuild for endpoint or mode changes."""

    def _make_adapter(self, isolated_context, isolated_machine):
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        adapter.setup(udp_host="192.168.1.10", timeout=1.0)
        return adapter

    def test_non_endpoint_change_returns_true_and_applies(
        self, isolated_context, isolated_machine
    ):
        """Timeout and magic changes apply to the live adapter."""
        adapter = self._make_adapter(isolated_context, isolated_machine)

        accepted = adapter.update_settings(
            udp_host="192.168.1.10", timeout=9.5, magic_number="0x77"
        )

        assert accepted is True
        assert adapter._rpc_timeout == 9.5
        assert adapter._magic == 0x77
        assert adapter._config["udp_host"] == "192.168.1.10"
        assert isinstance(adapter._backend, RpaDirectDriver)

    def test_endpoint_change_returns_false(
        self, isolated_context, isolated_machine
    ):
        """A new udp_host must request a rebuild."""
        adapter = self._make_adapter(isolated_context, isolated_machine)

        accepted = adapter.update_settings(
            udp_host="192.168.1.99", timeout=9.5
        )

        assert accepted is False

    def test_missing_endpoint_returns_false(
        self, isolated_context, isolated_machine
    ):
        """Clearing the endpoint must request a rebuild."""
        adapter = self._make_adapter(isolated_context, isolated_machine)

        accepted = adapter.update_settings(timeout=9.5)

        assert accepted is False

    def test_usb_endpoint_change_returns_false(
        self, isolated_context, isolated_machine
    ):
        """Switching from host to usb device must request a rebuild."""
        adapter = self._make_adapter(isolated_context, isolated_machine)

        accepted = adapter.update_settings(
            usb_device="/dev/ttyUSB0", timeout=9.5
        )

        assert accepted is False

    def test_tui_mode_change_returns_false(
        self, isolated_context, isolated_machine
    ):
        """Toggling the operating mode must request a rebuild."""
        adapter = self._make_adapter(isolated_context, isolated_machine)

        accepted = adapter.update_settings(
            udp_host="192.168.1.10", timeout=9.5, tui=True
        )

        assert accepted is False
        assert adapter._tui_mode is False

    def test_invalid_timeout_returns_false_and_keeps_state(
        self, isolated_context, isolated_machine
    ):
        """A rejected change must not mutate the live adapter."""
        adapter = self._make_adapter(isolated_context, isolated_machine)
        config_before = dict(adapter._config)

        accepted = adapter.update_settings(
            udp_host="192.168.1.10", timeout="abc"
        )

        assert accepted is False
        assert adapter._rpc_timeout == 1.0
        assert adapter._config == config_before

    def test_invalid_magic_returns_false_and_keeps_state(
        self, isolated_context, isolated_machine
    ):
        """An out-of-range magic must not mutate the live adapter."""
        adapter = self._make_adapter(isolated_context, isolated_machine)
        config_before = dict(adapter._config)

        accepted = adapter.update_settings(
            udp_host="192.168.1.10", magic_number="0xfff"
        )

        assert accepted is False
        assert adapter._magic is None
        assert adapter._config == config_before


class TestSeedMachineSpeedDefaults:
    """The adapter seeds Ruida speed defaults only while unconfigured."""

    @pytest.mark.parametrize(
        "tui", [DIRECT_MODE, RPC_MODE], ids=["direct", "rpc"]
    )
    def test_seeds_defaults_at_framework_defaults(self, isolated_context, tui):
        """A machine at framework defaults gets the Ruida speed limits."""
        from rayforge.machine.models.machine import Machine

        m = Machine(isolated_context)
        a = RuidaRPAAdapter(isolated_context, m)
        a._setup_implementation(tui=tui)

        assert m.max_cut_speed == DEFAULT_MAX_CUT_SPEED_MMPM
        assert m.max_travel_speed == DEFAULT_MAX_TRAVEL_SPEED_MMPM

    def test_does_not_overwrite_user_values(self, isolated_context):
        """User-configured speeds must never be clobbered by seeding."""
        from rayforge.machine.models.machine import Machine

        m = Machine(isolated_context)
        m.set_max_cut_speed(20000)
        m.set_max_travel_speed(50000)
        a = RuidaRPAAdapter(isolated_context, m)
        a._setup_implementation(tui=False)

        assert m.max_cut_speed == 20000
        assert m.max_travel_speed == 50000

    def test_off_main_thread_setup_schedules_seeding(
        self, isolated_context, monkeypatch
    ):
        """Setup off the main thread must not emit machine.changed there.

        Driver setup runs on the task manager thread. machine.changed
        listeners update GTK widgets, so the adapter has to apply the
        seeded speeds on the main thread instead of mutating the
        machine during setup.
        """
        from rayforge.machine.driver.ruidarpa import rpa_adapter as module
        from rayforge.machine.models.machine import Machine

        scheduled = []

        class RecordingTaskManager:
            def schedule_on_main_thread(self, callback, *args, **kwargs):
                scheduled.append((callback, args, kwargs))

        monkeypatch.setattr(module, "task_mgr", RecordingTaskManager())

        m = Machine(isolated_context)
        notifications = []
        m.changed.connect(
            lambda sender, **kwargs: notifications.append(
                threading.current_thread().name
            ),
            weak=False,
        )
        a = RuidaRPAAdapter(isolated_context, m)
        before = (m.max_cut_speed, m.max_travel_speed)

        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(a._setup_implementation).result(timeout=5)

        assert (m.max_cut_speed, m.max_travel_speed) == before
        assert notifications == []
        assert len(scheduled) == 1

        callback, args, kwargs = scheduled[0]
        callback(*args, **kwargs)

        assert (m.max_cut_speed, m.max_travel_speed) == (
            DEFAULT_MAX_CUT_SPEED_MMPM,
            DEFAULT_MAX_TRAVEL_SPEED_MMPM,
        )
        assert notifications == [threading.current_thread().name] * 2


class TestPowerFloorSetup:
    """The setup 'power_floor' var exposes VECTOR cut compensation floor."""

    def test_power_floor_var_present_with_driver_defaults(
        self, isolated_context, isolated_machine
    ):
        """get_setup_vars must expose a power_floor var with defaults."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        varset = adapter.get_setup_vars()
        pf_var = varset.get("power_floor")
        assert pf_var is not None
        assert isinstance(pf_var, FloatVar)
        assert pf_var.default == DEFAULT_POWER_FLOOR
        assert pf_var.min_val == 0.0
        assert pf_var.max_val == 100.0

        ipb_var = varset.get("image_power_bias")
        assert ipb_var is not None
        assert isinstance(ipb_var, FloatVar)
        assert ipb_var.default == DEFAULT_IMAGE_POWER_BIAS
        assert ipb_var.min_val == 0.0
        assert ipb_var.max_val == 100.0

    def test_power_floor_enabled_var_present_with_driver_defaults(
        self, isolated_context, isolated_machine
    ):
        """get_setup_vars must expose a power_floor_enabled var."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        varset = adapter.get_setup_vars()
        pfe_var = varset.get("power_floor_enabled")
        assert pfe_var is not None
        assert isinstance(pfe_var, BoolVar)
        assert pfe_var.default is False

        keys = [var.key for var in varset]
        assert keys.index("power_floor_enabled") < keys.index("power_floor")

    def test_power_scaling_enabled_var_present_with_driver_defaults(
        self, isolated_context, isolated_machine
    ):
        """get_setup_vars must expose a power_scaling_enabled var."""
        adapter = RuidaRPAAdapter(isolated_context, isolated_machine)
        varset = adapter.get_setup_vars()
        pse_var = varset.get("power_scaling_enabled")
        assert pse_var is not None
        assert isinstance(pse_var, BoolVar)
        assert pse_var.default is True

        keys = [var.key for var in varset]
        assert keys.index("power_scaling_enabled") < keys.index("power_floor")
