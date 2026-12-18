"""The ForgeFIRM driver against a fake machine served over HTTPS."""

import asyncio
from types import SimpleNamespace

import pytest
from forgefirm_fake import TOKEN, FakeMachine, make_cert, serve

from rayforge.machine.driver.driver import DeviceStatus
from rayforge.machine.driver.forgefirm import forgefirm_driver as drv
from rayforge.machine.driver.forgefirm.client import (
    ForgeFirmClient,
    ForgeFirmError,
    fetch_identity,
)
from rayforge.machine.driver.forgefirm.forgefirm_driver import (
    ForgeFirmDriver,
    ForgeFirmJobError,
)
from rayforge.machine.transport import TransportStatus
from rayforge.pipeline.artifact.encoded import MachineCodeOpMap

GCODE = """; Rayforge
G21
G90
(op 0)
G0 X1 Y1
G1 X2 Y1 S500
; op 1
G1 X2 Y2
G1 X1 Y2
M5
"""
# encoded line -> op: lines 4,5 are op 0; 7,8 are op 1; others none
LINE_TO_OP = [-1, -1, -1, -1, 0, 0, -1, 1, 1, -1]


class FakeOpMap:
    line_count = len(LINE_TO_OP)

    def op_for_line(self, i):
        return (
            LINE_TO_OP[i]
            if 0 <= i < len(LINE_TO_OP) and LINE_TO_OP[i] != -1
            else None
        )


@pytest.fixture
def cert(tmp_path):
    return make_cert(tmp_path)


async def make_driver(machine, cert, fingerprint=None):
    crt, key, fp = cert
    runner, port = await serve(machine, crt, key)
    d = ForgeFirmDriver(SimpleNamespace(), SimpleNamespace())
    d._host, d._token, d._fingerprint = (
        f"127.0.0.1:{port}",
        TOKEN,
        fingerprint or fp,
    )
    d._client = ForgeFirmClient(d._host, TOKEN, d._fingerprint)
    return d, runner


@pytest.fixture(autouse=True)
def fast_polls(monkeypatch, tmp_path):
    monkeypatch.setattr(drv, "POLL_BUSY_S", 0.01)
    monkeypatch.setattr(drv, "POLL_IDLE_S", 0.01)
    monkeypatch.setattr(drv, "RECONNECT_MIN_S", 0.05)
    monkeypatch.setattr(drv, "RECONNECT_MAX_S", 0.1)
    monkeypatch.setattr(drv, "_pin_file", lambda: tmp_path / "pins.json")


def test_op_map_class_is_what_we_assume():
    assert hasattr(MachineCodeOpMap, "op_for_line") and hasattr(
        MachineCodeOpMap, "line_count"
    )


@pytest.mark.asyncio
async def test_run_uploads_stripped_program_and_reports_each_op_once(cert):
    m = FakeMachine(lines_per_poll=1)
    d, runner = await make_driver(m, cert)
    done, finished = [], []
    d.job_finished.connect(lambda sender: finished.append(True), weak=False)
    try:
        await d.run(
            SimpleNamespace(text=GCODE, op_map=FakeOpMap()),
            None,
            None,
            on_command_done=lambda op: done.append(op),
        )
    finally:
        await d._client.close()
        await runner.cleanup()
    assert m.program == [
        "G21",
        "G90",
        "G0 X1 Y1",
        "G1 X2 Y1 S500",
        "G1 X2 Y2",
        "G1 X1 Y2",
        "M5",
    ]
    assert m.form == {"name": "rayforge", "unlock": "1"}
    assert done == [0, 1]
    assert finished == [True]


@pytest.mark.asyncio
async def test_async_progress_callback_is_awaited(cert):
    m = FakeMachine(lines_per_poll=3)
    d, runner = await make_driver(m, cert)
    seen = []

    async def cb(op):
        await asyncio.sleep(0)
        seen.append(op)

    try:
        await d.run(
            SimpleNamespace(text=GCODE, op_map=FakeOpMap()),
            None,
            None,
            on_command_done=cb,
        )
    finally:
        await d._client.close()
        await runner.cleanup()
    assert seen == [0, 1]


@pytest.mark.asyncio
async def test_a_failed_job_raises_with_the_machines_reason(cert):
    m = FakeMachine(lines_per_poll=1, fail_with="cooling gate is closed")
    d, runner = await make_driver(m, cert)
    try:
        with pytest.raises(ForgeFirmJobError, match="cooling gate is closed"):
            await d.run(
                SimpleNamespace(text=GCODE, op_map=FakeOpMap()), None, None
            )
    finally:
        await d._client.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_stop_aborts_and_run_reports_a_cancelled_job(cert, monkeypatch):
    monkeypatch.setattr(drv, "POLL_BUSY_S", 0.05)
    m = FakeMachine(lines_per_poll=0)  # never progresses
    d, runner = await make_driver(m, cert)
    try:
        task = asyncio.create_task(
            d.run(SimpleNamespace(text=GCODE, op_map=FakeOpMap()), None, None)
        )
        await asyncio.sleep(0.2)
        await d.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
    finally:
        await d._client.close()
        await runner.cleanup()
    assert m.aborted


@pytest.mark.asyncio
async def test_cancelling_the_run_task_aborts_the_machines_job(cert):
    m = FakeMachine(lines_per_poll=0)
    d, runner = await make_driver(m, cert)
    try:
        task = asyncio.create_task(
            d.run(SimpleNamespace(text=GCODE, op_map=FakeOpMap()), None, None)
        )
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        await d._client.close()
        await runner.cleanup()
    assert m.aborted


@pytest.mark.asyncio
async def test_status_blips_during_a_job_are_retried(cert):
    m = FakeMachine(lines_per_poll=1)
    m.job_errors = 3
    d, runner = await make_driver(m, cert)
    done = []
    try:
        await d.run(
            SimpleNamespace(text=GCODE, op_map=FakeOpMap()),
            None,
            None,
            on_command_done=done.append,
        )
    finally:
        await d._client.close()
        await runner.cleanup()
    assert done == [0, 1] and m.job_errors == 0


@pytest.mark.asyncio
async def test_losing_contact_for_too_long_ends_the_wait(cert, monkeypatch):
    monkeypatch.setattr(drv, "JOB_CONTACT_LOST_S", 0.1)
    m = FakeMachine(lines_per_poll=1)
    m.job_errors = 10_000
    d, runner = await make_driver(m, cert)
    try:
        with pytest.raises(ForgeFirmJobError, match="may still be running"):
            await d.run(
                SimpleNamespace(text=GCODE, op_map=FakeOpMap()), None, None
            )
    finally:
        await d._client.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_a_console_command_the_controller_rejects_is_reported(cert):
    m = FakeMachine(lines_per_poll=1, fail_with="error:22")
    d, runner = await make_driver(m, cert)
    try:
        with pytest.raises(ForgeFirmJobError, match="error:22"):
            await d.run_raw("G1 X1\nG1 X2\n")
    finally:
        await d._client.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_a_console_command_that_runs_returns(cert):
    m = FakeMachine(lines_per_poll=5)
    d, runner = await make_driver(m, cert)
    try:
        await d.run_raw("G0 X1\n")
    finally:
        await d._client.close()
        await runner.cleanup()
    assert m.program == ["G0 X1"]


@pytest.mark.asyncio
async def test_refused_program_never_reaches_the_machine(cert):
    m = FakeMachine()
    d, runner = await make_driver(m, cert)
    try:
        with pytest.raises(ForgeFirmJobError, match="system command"):
            await d.run(
                SimpleNamespace(text="G21\n$H\n", op_map=FakeOpMap()),
                None,
                None,
            )
    finally:
        await d._client.close()
        await runner.cleanup()
    assert m.program == []


@pytest.mark.asyncio
async def test_move_to_jogs_by_the_distance_from_the_head(cert):
    m = FakeMachine()
    d, runner = await make_driver(m, cert)
    try:
        await d.move_to(15.0, 5.0, speed=1200)
    finally:
        await d._client.close()
        await runner.cleanup()
    assert m.jogs == [
        {"x": "5.0000", "y": "-15.0000", "z": "0.0000", "feed": "1200"}
    ]


@pytest.mark.asyncio
async def test_a_wrong_fingerprint_is_refused(cert):
    m = FakeMachine()
    d, runner = await make_driver(m, cert, fingerprint="00" * 32)
    try:
        with pytest.raises(ForgeFirmError, match="fingerprint"):
            await d._client.motion_state()
    finally:
        await d._client.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_a_wrong_token_is_explained(cert):
    crt, key, fp = cert
    m = FakeMachine()
    runner, port = await serve(m, crt, key)
    c = ForgeFirmClient(f"127.0.0.1:{port}", "fft_" + "00" * 16, fp)
    try:
        with pytest.raises(ForgeFirmError, match="token was not accepted"):
            await c.job()
    finally:
        await c.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_connection_loop_connects_and_follows_events(cert):
    m = FakeMachine()
    d, runner = await make_driver(m, cert)
    statuses, states = [], []
    d.connection_status_changed.connect(
        lambda s, status, message=None: statuses.append(status), weak=False
    )
    d.state_changed.connect(
        lambda s, state: states.append(state.status), weak=False
    )
    try:
        await d._connect_implementation()
        await asyncio.sleep(0.6)
    finally:
        d._loop_task.cancel()
        await asyncio.gather(d._loop_task, return_exceptions=True)
        await d._client.close()
        await runner.cleanup()
    assert TransportStatus.CONNECTED in statuses
    assert DeviceStatus.HOLD in states  # from the job.paused event
    assert d.state.machine_pos == (10.0, 20.0, 3.0)


async def run_loop_for(d, seconds):
    await d._connect_implementation()
    await asyncio.sleep(seconds)
    d._loop_task.cancel()
    await asyncio.gather(d._loop_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_cleanly_closed_event_stream_reconnects_without_leaking(cert):
    m = FakeMachine()
    m.close_events = True
    d, runner = await make_driver(m, cert)
    statuses = []
    d.connection_status_changed.connect(
        lambda s, status, message=None: statuses.append(status), weak=False
    )
    try:
        await run_loop_for(d, 1.0)
        await asyncio.sleep(0.1)
        leftovers = [
            t
            for t in asyncio.all_tasks()
            if t.get_name().startswith("forgefirm ")
        ]
    finally:
        await d._client.close()
        await runner.cleanup()
    assert m.events_opened >= 3  # it noticed each close and came back
    assert TransportStatus.ERROR in statuses
    assert leftovers == []


@pytest.mark.asyncio
async def test_a_failed_poll_does_not_leave_the_old_stream_open(
    cert, monkeypatch
):
    m = FakeMachine()
    d, runner = await make_driver(m, cert)
    calls = {"n": 0}
    real = d._poll_once

    async def flaky():
        calls["n"] += 1
        if calls["n"] % 3 == 0:
            raise drv.ForgeFirmError("wifi blip")
        await real()

    monkeypatch.setattr(d, "_poll_once", flaky)
    try:
        await d._connect_implementation()
        peak = 0
        for _ in range(30):
            await asyncio.sleep(0.03)
            alive = [
                t
                for t in asyncio.all_tasks()
                if t.get_name() == "forgefirm events"
            ]
            peak = max(peak, len(alive))
        d._loop_task.cancel()
        await asyncio.gather(d._loop_task, return_exceptions=True)
        # The fake notices a closed stream only at its next write.
        await asyncio.sleep(0.5)
        still_open = m.events_open
    finally:
        await d._client.close()
        await runner.cleanup()
    assert m.events_opened >= 2 and peak == 1 and still_open == 0


@pytest.mark.asyncio
async def test_an_unexpected_error_does_not_end_the_connection_loop(
    cert, monkeypatch
):
    m = FakeMachine()
    d, runner = await make_driver(m, cert)
    calls = {"n": 0}

    async def broken():
        calls["n"] += 1
        raise KeyError("surprise")

    monkeypatch.setattr(d, "_poll_once", broken)
    try:
        await run_loop_for(d, 0.4)
    finally:
        await d._client.close()
        await runner.cleanup()
    assert calls["n"] >= 2


@pytest.mark.asyncio
async def test_dns_failure_is_a_forgefirm_error():
    with pytest.raises(ForgeFirmError, match="could not be resolved"):
        await fetch_identity("no-such-machine.invalid")


@pytest.mark.asyncio
async def test_the_first_fingerprint_is_remembered_and_trusted_once(
    monkeypatch,
):
    seen = []

    async def identity(host):
        seen.append(host)
        return {"tls_fingerprint": "AB" * 32}

    monkeypatch.setattr(drv, "fetch_identity", identity)
    d = ForgeFirmDriver(SimpleNamespace(), SimpleNamespace())
    d._host = "Forgefirm-1a2b"
    assert await d._pinned_fingerprint() == "AB" * 32
    assert await d._pinned_fingerprint() == "AB" * 32
    assert seen == ["Forgefirm-1a2b"]  # asked once, then remembered
    assert drv.load_pin("forgefirm-1a2b") == "AB" * 32


@pytest.mark.asyncio
async def test_a_machine_that_changes_certificate_is_refused(cert):
    m = FakeMachine()
    crt, key, _fp = cert
    runner, port = await serve(m, crt, key)
    host = f"127.0.0.1:{port}"
    drv.save_pin(host, "00" * 32)  # remembered from an earlier machine
    d = ForgeFirmDriver(SimpleNamespace(), SimpleNamespace())
    d._host, d._token = host, TOKEN
    try:
        d._client = ForgeFirmClient(host, TOKEN, await d._pinned_fingerprint())
        with pytest.raises(ForgeFirmError, match="fingerprint"):
            await d._poll_once()
    finally:
        await d._client.close()
        await runner.cleanup()
