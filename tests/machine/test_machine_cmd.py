import asyncio
from functools import partial
from unittest.mock import AsyncMock, MagicMock, PropertyMock

import pluggy
import pytest
import pytest_asyncio
from raygeo.ops import Ops
from raygeo.ops.axis import Axis
from raygeo.ops.state import PowerMode
from raygeo.ops.types import CommandType

from rayforge.core.config import ConfigManager
from rayforge.core.doc import Doc
from rayforge.machine.cmd import (
    JobAlreadyRunningError,
    MachineCmd,
    _build_frame_trace,
    _frame_rect_corners,
    _frame_trace_corners,
    _job_frame_rect,
)
from rayforge.machine.driver.driver import (
    FRAME_LAYER_UID,
    FRAME_WORKPIECE_UID,
    FrameCorner,
    build_frame_ops,
)
from rayforge.machine.job_status import JobKind, JobOutcome
from rayforge.machine.models.machine import Machine
from rayforge.pipeline.artifact import JobArtifact
from rayforge.pipeline.encode_inputs import encode_gcode
from rayforge.shared.tasker.manager import TaskManager

hookimpl = pluggy.HookimplMarker("rayforge")


class HookRecorder:
    """A rayforge plugin that records every job monitoring hook call."""

    def __init__(self):
        self.events: list[tuple] = []

    @hookimpl
    def on_job_started(self, status):
        self.events.append(("on_job_started", status))

    @hookimpl
    def on_job_updated(self, status):
        self.events.append(("on_job_updated", status))

    @hookimpl
    def on_job_paused(self, status):
        self.events.append(("on_job_paused", status))

    @hookimpl
    def on_job_resumed(self, status):
        self.events.append(("on_job_resumed", status))

    @hookimpl
    def on_job_finished(self, status, outcome, message=""):
        self.events.append(("on_job_finished", status, outcome, message))


@pytest_asyncio.fixture(autouse=True)
async def task_mgr(monkeypatch):
    """
    Provides a test-isolated TaskManager, configured to bridge its main-thread
    callbacks to the asyncio event loop. This instance replaces the global
    task_mgr for the duration of the tests in this module.
    """
    main_loop = asyncio.get_running_loop()

    def asyncio_scheduler(callback, *args, **kwargs):
        # Use call_soon_threadsafe because the TaskManager runs on a separate
        # thread and schedules callbacks onto this main loop.
        main_loop.call_soon_threadsafe(partial(callback, *args, **kwargs))

    # Instantiate the TaskManager with our custom scheduler
    tm = TaskManager(main_thread_scheduler=asyncio_scheduler)

    # Patch the global singleton where it is imported and used by other modules
    monkeypatch.setattr("rayforge.machine.models.machine.task_mgr", tm)

    yield tm

    # Properly shut down the manager and its thread after tests are done
    tm.shutdown()


@pytest.fixture(autouse=True)
def test_config_manager(tmp_path, monkeypatch):
    """Provides a test-isolated ConfigManager."""
    mock_config_mgr = MagicMock(spec=ConfigManager)
    yield mock_config_mgr


@pytest.fixture
def machine(lite_context):
    """Provides a default Machine instance with NoDeviceDriver."""
    m = Machine(lite_context)
    lite_context.machine_mgr.add_machine(m)
    return m


@pytest.fixture
def machine_cmd(doc_editor):
    """Provides a MachineCmd instance."""
    return MachineCmd(doc_editor)


@pytest.fixture
def simple_ops():
    """Creates a simple Ops object with a few commands."""
    ops = Ops()
    ops.move_to(10, 10, 0)
    ops.line_to(20, 10, 0)
    ops.line_to(20, 20, 0)
    return ops


@pytest.fixture
def job_artifact(simple_ops, machine):
    """Creates a JobArtifact containing simple_ops with encoded G-code."""
    encoded = encode_gcode(simple_ops, machine, Doc())
    return JobArtifact(
        ops=simple_ops,
        distance=simple_ops.distance(),
        generation_id=1,
        encoded_output=encoded,
    )


async def wait_for_tasks_to_finish(task_mgr: TaskManager):
    """
    Asynchronously waits for the task manager to become idle.
    """
    # Yield to the loop to ensure pending callbacks (like adding tasks) run
    # first
    await asyncio.sleep(0)

    # Use the now-correct, thread-safe wait_until_settled in a non-blocking way
    if await asyncio.to_thread(task_mgr.wait_until_settled, 2000):
        return
    pytest.fail("Task manager did not become idle in time.")


class TestMachineCmdJobMonitoring:
    """Test suite for the job monitoring orchestration in MachineCmd."""

    @pytest.mark.asyncio
    async def test_send_job_granular_progress(
        self,
        machine_cmd,
        doc_editor,
        machine,
        simple_ops,
        job_artifact,
        mocker,
    ):
        """
        Tests the full monitoring flow for a driver that reports
        granular progress.
        """
        assert machine.driver.reports_granular_progress is True

        # --- Arrange ---
        job_started_spy = MagicMock()
        progress_updated_spy = MagicMock()
        job_finished_spy = MagicMock()

        machine_cmd.job_started.connect(job_started_spy)
        machine.job_finished.connect(job_finished_spy)

        # --- Act ---
        # Layer progress spy AFTER the job starts and monitor is created
        def on_job_started(sender):
            monitor = machine_cmd._current_monitor
            assert monitor is not None
            monitor.progress_updated.connect(progress_updated_spy)

        job_started_spy.side_effect = on_job_started

        await machine_cmd._run_send_action(
            job_artifact, machine, on_progress=lambda metrics: None
        )

        # Yield control to the event loop to allow signal handlers
        # (like cleanup_monitor) that were scheduled with `call_soon`
        # to run before we proceed with assertions.
        await asyncio.sleep(0)

        # The job's machine hours update re-emits machine.changed via
        # the scheduler, which arms a debounced rebuild. Settle the
        # editor so no rebuild task lingers into teardown.
        await doc_editor.wait_until_settled()

        # --- Assert ---
        # 1. Verify job lifecycle signals
        job_started_spy.assert_called_once()
        job_finished_spy.assert_called_once()
        assert machine_cmd._current_monitor is None  # Check cleanup

        # 2. Verify granular progress updates
        # The JobMonitor sends updates for all commands, including those with
        # zero distance (like MoveToCommand), plus a final 100% update when
        # the job completes.
        # We must calculate the expected number of calls by counting all cmds.
        expected_call_count = len(simple_ops) + 1
        assert progress_updated_spy.call_count == expected_call_count

    @pytest.mark.asyncio
    async def test_current_monitor_lifecycle(
        self,
        machine_cmd,
        doc_editor,
        machine,
        job_artifact,
    ):
        """
        The monitor exists while the job runs and is cleaned up after.
        """
        assert machine_cmd.current_monitor is None

        def on_job_started(sender):
            assert machine_cmd.current_monitor is not None

        machine_cmd.job_started.connect(on_job_started)

        await machine_cmd._run_send_action(
            job_artifact, machine, on_progress=lambda metrics: None
        )

        await asyncio.sleep(0)
        await doc_editor.wait_until_settled()

        assert machine_cmd.current_monitor is None

    @pytest.mark.asyncio
    async def test_send_job_non_granular_progress(
        self,
        machine_cmd,
        doc_editor,
        machine,
        simple_ops,
        job_artifact,
        mocker,
    ):
        """
        Tests the monitoring flow for a driver that does not report
        granular progress.
        """
        # --- Arrange ---
        mocker.patch.object(
            type(machine),
            "reports_granular_progress",
            new_callable=PropertyMock,
            return_value=False,
        )
        assert not machine.reports_granular_progress

        async def mock_run_and_finish(*args, **kwargs):
            # Simulate work and signal finish
            await asyncio.sleep(0)
            machine.driver.job_finished.send(machine.driver)

        run_mock = mocker.patch.object(
            machine.driver, "run", side_effect=mock_run_and_finish
        )

        # Use an asyncio.Event for robust synchronization
        job_finished_event = asyncio.Event()
        job_finished_spy = MagicMock(
            side_effect=lambda *a, **kw: job_finished_event.set()
        )

        machine.job_finished.connect(job_finished_spy)

        # --- Act ---
        await machine_cmd._run_send_action(
            job_artifact, machine, on_progress=lambda metrics: None
        )

        # Explicitly wait for the job_finished signal
        # handler to run. This eliminates the race condition.
        await asyncio.wait_for(job_finished_event.wait(), timeout=1)

        # The job's machine hours update re-emits machine.changed via
        # the scheduler, which arms a debounced rebuild. Settle the
        # editor so no rebuild task lingers into teardown.
        await doc_editor.wait_until_settled()

        # --- Assert ---
        # 1. Verify driver was called correctly
        run_mock.assert_called_once()
        assert run_mock.call_args.kwargs["on_command_done"] is None

        # 2. Verify job lifecycle signals fired
        job_finished_spy.assert_called_once()

        # 3. Verify cleanup happened
        assert machine_cmd._current_monitor is None

    @pytest.mark.asyncio
    async def test_second_job_rejected_with_actionable_error(
        self, machine_cmd, doc_editor, machine, job_artifact
    ):
        """
        Starting a second job while one runs must raise a dedicated
        error whose message tells the user what to do (Stop), and must
        not clobber the running job's monitor.
        """
        running_monitor = MagicMock()
        machine_cmd._current_monitor = running_monitor

        with pytest.raises(JobAlreadyRunningError) as excinfo:
            await machine_cmd._run_send_action(
                job_artifact, machine, on_progress=lambda metrics: None
            )

        assert "Stop" in str(excinfo.value)
        assert machine_cmd._current_monitor is running_monitor

        # Settle the editor so a rebuild armed during the test cannot
        # linger into the strict no-lingering-tasks teardown check.
        await doc_editor.wait_until_settled()

    @pytest.mark.asyncio
    async def test_send_job_notifies_user_of_running_job(
        self, machine_cmd, doc_editor, machine, mocker
    ):
        """
        The rejection must surface as a user notification carrying the
        actionable message. Unlike real failures, the refusal is fully
        handled: it is not re-raised and is not prefixed with
        'Sending failed'.
        """
        notification_spy = MagicMock()
        machine_cmd._editor.notification_requested.connect(notification_spy)
        mocker.patch.object(
            machine_cmd,
            "_start_job",
            new_callable=mocker.AsyncMock,
            side_effect=JobAlreadyRunningError("A job is already running."),
        )

        await machine_cmd.send_job(machine)

        notification_spy.assert_called_once()
        message = notification_spy.call_args.kwargs["message"]
        assert "already running" in message
        assert "Sending failed" not in message

        # Settle the editor so a rebuild armed during the test cannot
        # linger into the strict no-lingering-tasks teardown check.
        await doc_editor.wait_until_settled()


class TestMachineCmdJobEventHooks:
    """End-to-end emission of the addon job monitoring hooks."""

    @pytest.fixture
    def recorder(self, lite_context):
        """Registers a hook recorder plugin with the app context."""
        recorder = HookRecorder()
        lite_context.plugin_mgr.register(recorder)
        return recorder

    @pytest.mark.asyncio
    async def test_send_job_reports_lifecycle(
        self,
        machine_cmd,
        doc_editor,
        machine,
        job_artifact,
        recorder,
    ):
        await machine_cmd._run_send_action(
            job_artifact, machine, on_progress=None
        )
        await asyncio.sleep(0)
        await doc_editor.wait_until_settled()

        names = [event[0] for event in recorder.events]
        assert names[0] == "on_job_started"
        assert names[-1] == "on_job_finished"

        started_status = recorder.events[0][1]
        assert started_status.kind == JobKind.SEND
        assert started_status.machine_id == machine.id

        _, final_status, outcome, message = recorder.events[-1]
        assert outcome == JobOutcome.COMPLETED
        assert message == ""
        assert final_status.progress_fraction == 1.0
        assert machine.current_job is None

    @pytest.mark.asyncio
    async def test_current_job_snapshot_is_live_during_job(
        self,
        machine_cmd,
        doc_editor,
        machine,
        job_artifact,
        recorder,
    ):
        snapshots = []

        def on_job_started(sender):
            snapshots.append(machine.current_job)

        machine_cmd.job_started.connect(on_job_started)

        await machine_cmd._run_send_action(
            job_artifact, machine, on_progress=None
        )
        await asyncio.sleep(0)
        await doc_editor.wait_until_settled()

        assert len(snapshots) == 1
        assert snapshots[0] is not None
        assert snapshots[0].kind == JobKind.SEND
        assert snapshots[0].machine_id == machine.id
        assert machine.current_job is None

    @pytest.mark.asyncio
    async def test_cancelled_job_reports_cancelled(
        self,
        machine_cmd,
        doc_editor,
        machine,
        job_artifact,
        recorder,
        mocker,
    ):
        mocker.patch.object(
            machine.driver, "run", side_effect=asyncio.CancelledError
        )

        with pytest.raises(asyncio.CancelledError):
            await machine_cmd._run_send_action(
                job_artifact, machine, on_progress=None
            )
        await asyncio.sleep(0)
        await doc_editor.wait_until_settled()

        names = [event[0] for event in recorder.events]
        assert names[0] == "on_job_started"
        _, final_status, outcome, _message = recorder.events[-1]
        assert outcome == JobOutcome.CANCELLED
        assert final_status.progress_fraction < 1.0
        assert machine.current_job is None

    @pytest.mark.asyncio
    async def test_graceful_stop_reports_cancelled_with_partial_hours(
        self,
        machine_cmd,
        doc_editor,
        machine,
        job_artifact,
        recorder,
        mocker,
        task_mgr,
    ):
        """The Stop button cancels through driver.cancel(); a driver
        that stops gracefully lets run() return normally. The job is
        reported CANCELLED, cleans up its monitor, and books the elapsed
        run time rather than the full estimate or zero hours."""
        hours_mock = mocker.patch.object(machine, "add_machine_hours")
        cancel_mock = mocker.patch.object(
            machine.driver, "cancel", new_callable=mocker.AsyncMock
        )
        timing: dict[str, float] = {}

        async def run_until_stopped(*args, **kwargs):
            monitor = machine_cmd._current_monitor
            # Simulate the job running most of its modeled duration
            # before the user presses Stop.
            if monitor is not None and monitor.estimated_seconds:
                timing["estimated_seconds"] = monitor.estimated_seconds
                monitor.start_time -= monitor.estimated_seconds * 0.8
            machine_cmd.cancel_job(machine)
            await asyncio.sleep(0)
            # Graceful drivers resolve run() after stopping the machine
            # instead of raising CancelledError.

        mocker.patch.object(
            machine.driver, "run", side_effect=run_until_stopped
        )

        await machine_cmd._run_send_action(
            job_artifact, machine, on_progress=None
        )
        await wait_for_tasks_to_finish(task_mgr)
        await asyncio.sleep(0)
        await doc_editor.wait_until_settled()

        cancel_mock.assert_awaited_once()
        hours_mock.assert_called_once()
        booked_hours = hours_mock.call_args.args[0]
        estimated_hours = timing["estimated_seconds"] / 3600.0
        assert 0 < booked_hours < estimated_hours
        assert booked_hours == pytest.approx(
            0.8 * timing["estimated_seconds"] / 3600.0, rel=0.05
        )
        assert machine_cmd._current_monitor is None
        _, final_status, outcome, _message = recorder.events[-1]
        assert outcome == JobOutcome.CANCELLED
        assert final_status.progress_fraction < 1.0
        assert machine.current_job is None

    @pytest.mark.asyncio
    async def test_early_normal_return_without_stop_is_cancelled(
        self,
        machine_cmd,
        doc_editor,
        machine,
        job_artifact,
        recorder,
        mocker,
        task_mgr,
    ):
        """A granular driver or controller can end a job early (a
        stop/flush, start timeout or swallowed abort) and let run()
        return normally without the user pressing Stop. With the monitor
        short of full progress, the run is CANCELLED, not COMPLETED, and
        does not book the full estimated hours."""
        assert machine.reports_granular_progress is True
        hours_mock = mocker.patch.object(machine, "add_machine_hours")

        async def run_returns_early(*args, **kwargs):
            # The driver/controller stopped on its own and resolved
            # run() normally; no cancel_job() and no progress callbacks.
            await asyncio.sleep(0)
            # Simulate an instant early return: no machine time elapses,
            # so move the start to the return moment and exclude the
            # wall-clock scheduling latency of the mocked await.
            early_monitor = machine_cmd._current_monitor
            if early_monitor is not None:
                early_monitor.start_time += (
                    early_monitor.status.elapsed_seconds
                )

        mocker.patch.object(
            machine.driver, "run", side_effect=run_returns_early
        )

        await machine_cmd._run_send_action(
            job_artifact, machine, on_progress=None
        )
        await wait_for_tasks_to_finish(task_mgr)
        await asyncio.sleep(0)
        await doc_editor.wait_until_settled()

        hours_mock.assert_called_once()
        booked_hours = hours_mock.call_args.args[0]
        # The mocked run returns almost immediately, so essentially no
        # machine time elapsed; certainly never the full estimate.
        assert booked_hours == pytest.approx(0.0, abs=1e-6)
        assert machine_cmd._current_monitor is None
        _, final_status, outcome, _message = recorder.events[-1]
        assert outcome == JobOutcome.CANCELLED
        assert final_status.progress_fraction < 1.0
        assert machine.current_job is None

    @pytest.mark.asyncio
    async def test_failed_job_reports_error_message(
        self,
        machine_cmd,
        doc_editor,
        machine,
        job_artifact,
        recorder,
        mocker,
    ):
        mocker.patch.object(
            machine.driver, "run", side_effect=ValueError("boom")
        )

        with pytest.raises(ValueError):
            await machine_cmd._run_send_action(
                job_artifact, machine, on_progress=None
            )
        await asyncio.sleep(0)
        await doc_editor.wait_until_settled()

        _, _final_status, outcome, message = recorder.events[-1]
        assert outcome == JobOutcome.FAILED
        assert message == "boom"
        assert machine.current_job is None

    @pytest.mark.asyncio
    async def test_frame_job_reports_frame_kind(
        self,
        machine_cmd,
        doc_editor,
        machine,
        job_artifact,
        recorder,
        mocker,
    ):
        mocker.patch.object(machine.driver, "frame", new_callable=AsyncMock)

        await machine_cmd._run_frame_action(
            job_artifact, machine, on_progress=None
        )
        await asyncio.sleep(0)
        await doc_editor.wait_until_settled()

        started_status = recorder.events[0][1]
        assert started_status.kind == JobKind.FRAME
        outcome = recorder.events[-1][2]
        assert outcome == JobOutcome.COMPLETED
        assert machine.current_job is None


class TestMachineCmdPointerDryRun:
    """Tests for pointer dry-run generation in _start_job."""

    @pytest.fixture
    def pipeline_mocks(self, machine_cmd, mocker):
        pipeline = machine_cmd._editor.pipeline
        invalidate_spy = MagicMock()
        mocker.patch.object(
            pipeline, "invalidate_job_output", side_effect=invalidate_spy
        )
        return pipeline, invalidate_spy

    @pytest.mark.asyncio
    async def test_dry_run_shifts_only_during_generation(
        self,
        machine_cmd,
        doc_editor,
        machine,
        job_artifact,
        pipeline_mocks,
        mocker,
    ):
        """The shift flag is set for job generation and cleared right
        after; the shifted output is invalidated before and after so a
        regular send regenerates unshifted G-code."""
        self._enable_pointer_offset(machine)
        pipeline, invalidate_spy = pipeline_mocks
        handle = pipeline.artifact_store.put(job_artifact, creator_tag="test")
        flags_during_generation = []

        async def fake_generate(setup_uids=None):
            flags_during_generation.append(machine.pointer_job_shift_enabled)
            return handle

        mocker.patch.object(
            pipeline,
            "generate_job_artifact_async",
            side_effect=fake_generate,
        )
        actions = []

        async def final_job_action(
            artifact, machine, on_progress, dry_run=False
        ):
            actions.append(artifact)

        await machine_cmd._start_job(
            machine,
            final_job_action=final_job_action,
            pointer_dry_run=True,
        )

        assert flags_during_generation == [True]
        assert machine.pointer_job_shift_enabled is False
        assert invalidate_spy.call_count == 2
        assert actions == [job_artifact]

        # Enabling the pointer offset emits machine.changed, which arms
        # a debounced rebuild. Settle the editor so no rebuild task
        # lingers into teardown.
        await doc_editor.wait_until_settled()

    @pytest.mark.asyncio
    async def test_dry_run_ignored_without_pointer_offset(
        self,
        machine_cmd,
        doc_editor,
        machine,
        job_artifact,
        pipeline_mocks,
        mocker,
    ):
        """Without an enabled pointer offset, a dry-run send behaves
        like a regular send."""
        pipeline, invalidate_spy = pipeline_mocks
        handle = pipeline.artifact_store.put(job_artifact, creator_tag="test")

        async def fake_generate(setup_uids=None):
            return handle

        mocker.patch.object(
            pipeline,
            "generate_job_artifact_async",
            side_effect=fake_generate,
        )
        actions = []

        async def final_job_action(
            artifact, machine, on_progress, dry_run=False
        ):
            actions.append(artifact)

        await machine_cmd._start_job(
            machine,
            final_job_action=final_job_action,
            pointer_dry_run=True,
        )

        assert machine.pointer_job_shift_enabled is False
        assert invalidate_spy.call_count == 0
        assert actions == [job_artifact]

        # _start_job can emit machine.changed and arm a debounced
        # rebuild. Settle the editor so no task lingers into teardown.
        await doc_editor.wait_until_settled()

    @pytest.mark.asyncio
    async def test_regular_send_never_shifts(
        self,
        machine_cmd,
        doc_editor,
        machine,
        job_artifact,
        pipeline_mocks,
        mocker,
    ):
        self._enable_pointer_offset(machine)
        pipeline, invalidate_spy = pipeline_mocks
        handle = pipeline.artifact_store.put(job_artifact, creator_tag="test")

        async def fake_generate(setup_uids=None):
            return handle

        mocker.patch.object(
            pipeline,
            "generate_job_artifact_async",
            side_effect=fake_generate,
        )

        async def final_job_action(
            artifact, machine, on_progress, dry_run=False
        ):
            pass

        await machine_cmd._start_job(
            machine, final_job_action=final_job_action
        )

        assert machine.pointer_job_shift_enabled is False
        assert invalidate_spy.call_count == 0

        # Enabling the pointer offset emits machine.changed, which arms
        # a debounced rebuild. Settle the editor so no rebuild task
        # lingers into teardown.
        await doc_editor.wait_until_settled()

    @staticmethod
    def _enable_pointer_offset(machine):
        head = machine.get_default_laser_head()
        assert head is not None
        head.set_pointer_offset(10.0, 20.0)
        head.set_pointer_offset_enabled(True)
        return machine


class TestMachineCmdJobPowerCap:
    """The pointer dry-run caps encoded power at the framing power."""

    def test_power_cap_none_without_dry_run(self, machine):
        assert machine.get_job_power_cap() is None

    def test_power_cap_is_framing_power_during_dry_run(self, machine):
        head = machine.get_default_laser_head()
        assert head is not None
        head.set_frame_power(0.1)

        machine.pointer_job_shift_enabled = True
        try:
            assert machine.get_job_power_cap() == pytest.approx(0.1)
        finally:
            machine.pointer_job_shift_enabled = False

        assert machine.get_job_power_cap() is None

    def test_power_cap_zero_disables_beam(self, machine):
        head = machine.get_default_laser_head()
        assert head is not None
        head.set_frame_power(0.0)

        machine.pointer_job_shift_enabled = True
        try:
            assert machine.get_job_power_cap() == 0.0
        finally:
            machine.pointer_job_shift_enabled = False

    def test_power_cap_none_without_head(self, machine):
        machine.heads.clear()
        machine.pointer_job_shift_enabled = True
        try:
            assert machine.get_job_power_cap() is None
        finally:
            machine.pointer_job_shift_enabled = False


class TestMachineCmdJog:
    """Test suite for the jogging functionality in MachineCmd."""

    @pytest.mark.asyncio
    async def test_jog_with_deltas(
        self, machine_cmd, machine, mocker, task_mgr
    ):
        """
        Test jogging using the dictionary of deltas.
        """
        # --- Arrange ---
        # Use a full AsyncMock replacement for machine.jog to avoid
        # dependency on Machine logic or driver state, and ensure correct
        # awaitable return for TaskManager.
        jog_mock = mocker.patch.object(
            machine, "jog", new_callable=mocker.AsyncMock
        )

        # --- Act ---
        # Jog X axis by 10mm at 1000mm/min
        deltas = {Axis.X: 10.0}
        machine_cmd.jog(machine, deltas, 1000)

        await wait_for_tasks_to_finish(task_mgr)

        # --- Assert ---
        # MachineCmd.jog should delegate to Machine.jog
        jog_mock.assert_called_once_with(deltas, 1000)

    @pytest.mark.asyncio
    async def test_jog_multi_axis(
        self, machine_cmd, machine, mocker, task_mgr
    ):
        """
        Test jogging multiple axes.
        """
        # --- Arrange ---
        jog_mock = mocker.patch.object(
            machine, "jog", new_callable=mocker.AsyncMock
        )

        # --- Act ---
        deltas = {Axis.X: 5.0, Axis.Y: -5.0}
        machine_cmd.jog(machine, deltas, 1500)

        await wait_for_tasks_to_finish(task_mgr)

        # --- Assert ---
        # Verify call arguments to Machine.jog
        jog_mock.assert_called_once_with(deltas, 1500)


class TestMachineCmdMoveTo:
    """Test suite for the absolute move_to command in MachineCmd."""

    @pytest.mark.asyncio
    async def test_move_to_xy(self, machine_cmd, machine, mocker, task_mgr):
        move_mock = mocker.patch.object(
            machine.driver, "move_to", new_callable=mocker.AsyncMock
        )

        machine_cmd.move_to(machine, 10.0, 20.0)

        await wait_for_tasks_to_finish(task_mgr)
        move_mock.assert_called_once_with(10.0, 20.0, None, None)

    @pytest.mark.asyncio
    async def test_move_to_xyz(self, machine_cmd, machine, mocker, task_mgr):
        move_mock = mocker.patch.object(
            machine.driver, "move_to", new_callable=mocker.AsyncMock
        )

        machine_cmd.move_to(machine, 10.0, 20.0, 5.0)

        await wait_for_tasks_to_finish(task_mgr)
        move_mock.assert_called_once_with(10.0, 20.0, 5.0, None)

    @pytest.mark.asyncio
    async def test_move_to_with_speed(
        self, machine_cmd, machine, mocker, task_mgr
    ):
        move_mock = mocker.patch.object(
            machine.driver, "move_to", new_callable=mocker.AsyncMock
        )

        machine_cmd.move_to(machine, 10.0, 20.0, speed=6000)

        await wait_for_tasks_to_finish(task_mgr)
        move_mock.assert_called_once_with(10.0, 20.0, None, 6000)


class TestMachineCmdLaserPower:
    """Test suite for manual laser power commands."""

    @pytest.mark.asyncio
    async def test_set_focus_power_uses_explicit_machine(
        self, machine_cmd, doc_editor, machine, mocker, task_mgr
    ):
        head = machine.get_default_head()
        set_focus_power_mock = mocker.patch.object(
            machine, "set_focus_power", new_callable=mocker.AsyncMock
        )

        machine_cmd.set_focus_power(head, 0.25, machine)

        await wait_for_tasks_to_finish(task_mgr)

        set_focus_power_mock.assert_called_once_with(head, 0.25)

        # Setting up the machine arms a debounced intent rebuild. Settle
        # the editor so the rebuild cannot outlive the test.
        await doc_editor.wait_until_settled()

    @pytest.mark.asyncio
    async def test_set_power_uses_explicit_machine(
        self, machine_cmd, doc_editor, machine, mocker, task_mgr
    ):
        head = machine.get_default_head()
        set_power_mock = mocker.patch.object(
            machine, "set_power", new_callable=mocker.AsyncMock
        )

        machine_cmd.set_power(head, 0.5, machine)

        await wait_for_tasks_to_finish(task_mgr)

        set_power_mock.assert_called_once_with(head, 0.5)

        # Setting up the machine arms a debounced intent rebuild. Settle
        # the editor so the rebuild cannot outlive the test.
        await doc_editor.wait_until_settled()

    @pytest.mark.asyncio
    async def test_set_focus_power_reports_success(
        self, machine_cmd, doc_editor, machine, mocker, task_mgr
    ):
        head = machine.get_default_head()
        mocker.patch.object(
            machine, "set_focus_power", new_callable=mocker.AsyncMock
        )
        done = []

        machine_cmd.set_focus_power(head, 0.25, machine, when_done=done.append)

        await wait_for_tasks_to_finish(task_mgr)
        await asyncio.sleep(0.05)

        assert len(done) == 1
        assert done[0].get_status() == "completed"

        # Setting up the machine arms a debounced intent rebuild. Settle
        # the editor so the rebuild cannot outlive the test.
        await doc_editor.wait_until_settled()

    @pytest.mark.asyncio
    async def test_set_focus_power_reports_failure(
        self, machine_cmd, doc_editor, machine, mocker, task_mgr
    ):
        head = machine.get_default_head()
        mocker.patch.object(
            machine,
            "set_focus_power",
            side_effect=RuntimeError("no session"),
        )
        done = []

        machine_cmd.set_focus_power(head, 0.25, machine, when_done=done.append)

        await wait_for_tasks_to_finish(task_mgr)
        await asyncio.sleep(0.05)

        assert len(done) == 1
        assert done[0].get_status() == "failed"

        # Setting up the machine arms a debounced intent rebuild. Settle
        # the editor so the rebuild cannot outlive the test.
        await doc_editor.wait_until_settled()


def _frame_corners() -> list[FrameCorner]:
    """A closed flat frame outline in trace order."""
    return [
        (10.0, 20.0, None),
        (10.0, 40.0, None),
        (30.0, 40.0, None),
        (30.0, 20.0, None),
        (10.0, 20.0, None),
    ]


class TestBuildFrameOps:
    """The default frame opstream is a well-formed job for encoders."""

    def test_structured_markers_wrap_the_trace(self):
        ops = build_frame_ops(_frame_corners(), 6000, "head0")

        assert ops.command_type(0) == CommandType.JOB_START
        assert ops.command_type(1) == CommandType.LAYER_START
        assert ops.command_type(2) == CommandType.WORKPIECE_START
        assert ops.layer_uid(1) == FRAME_LAYER_UID
        assert ops.workpiece_uid(2) == FRAME_WORKPIECE_UID
        count = ops.len()
        assert ops.command_type(count - 3) == CommandType.WORKPIECE_END
        assert ops.command_type(count - 2) == CommandType.LAYER_END
        assert ops.command_type(count - 1) == CommandType.JOB_END

    def test_state_ops_come_from_arguments(self):
        ops = build_frame_ops(
            _frame_corners(), 1234, "head0", power_fraction=0.5
        )

        assert ops.command_type(3) == CommandType.SET_HEAD
        assert ops.head_uid(3) == "head0"
        assert ops.command_type(4) == CommandType.SET_POWER
        assert ops.power(4) == pytest.approx(0.5)
        assert ops.command_type(5) == CommandType.SET_POWER_MODE
        assert ops.power_mode(5) == PowerMode.CONSTANT
        assert ops.command_type(6) == CommandType.SET_FEED_RATE
        assert ops.rate(6) == 1234

    def test_headless_frame_omits_set_head(self):
        ops = build_frame_ops(_frame_corners(), 6000, None)

        assert not any(
            ops.command_type(i) == CommandType.SET_HEAD
            for i in range(ops.len())
        )

    def test_trace_follows_corners(self):
        ops = build_frame_ops(_frame_corners(), 6000, "head0")

        moves = [ops.endpoint(i) for i in range(7, ops.len() - 3)]
        assert moves == [
            (10.0, 20.0, 0.0),
            (10.0, 40.0, 0.0),
            (30.0, 40.0, 0.0),
            (30.0, 20.0, 0.0),
            (10.0, 20.0, 0.0),
        ]

    def test_trace_runs_without_stops_between_corners(self):
        ops = build_frame_ops(_frame_corners(), 6000, "head0")

        moving = [ops.command_type(i) for i in range(7, ops.len() - 3)]
        assert moving == [CommandType.MOVE_TO] + [CommandType.LINE_TO] * 4

    def test_rotary_extra_axes_are_carried(self):
        corners = [
            (0.0, 0.0, {Axis.A: 0.0}),
            (10.0, 0.0, {Axis.A: 90.0}),
            (10.0, 5.0, {Axis.A: 180.0}),
            (0.0, 5.0, {Axis.A: 270.0}),
            (0.0, 0.0, {Axis.A: 0.0}),
        ]

        ops = build_frame_ops(corners, 6000, "head0")

        moves = [
            (ops.endpoint(i), ops.extra_axes(i))
            for i in range(7, ops.len() - 3)
        ]
        assert moves[0] == ((0.0, 0.0, 0.0), {Axis.A: 0.0})
        assert moves[1] == ((10.0, 0.0, 0.0), {Axis.A: 90.0})
        assert moves[2] == ((10.0, 5.0, 0.0), {Axis.A: 180.0})
        assert moves[3] == ((0.0, 5.0, 0.0), {Axis.A: 270.0})
        assert moves[4] == ((0.0, 0.0, 0.0), {Axis.A: 0.0})

    def test_corner_pause_emits_dwell(self):
        ops = build_frame_ops(
            _frame_corners(), 6000, "head0", corner_pause_s=0.5
        )

        dwells = [
            ops.dwell_duration(i)
            for i in range(ops.len())
            if ops.command_type(i) == CommandType.DWELL
        ]
        assert dwells == [500.0, 500.0, 500.0, 500.0]

    def test_repeat_does_not_duplicate_markers(self):
        ops = build_frame_ops(_frame_corners(), 6000, "head0", repeat_count=3)

        def count(command_type):
            return sum(
                1
                for i in range(ops.len())
                if ops.command_type(i) == command_type
            )

        assert count(CommandType.JOB_START) == 1
        assert count(CommandType.LAYER_START) == 1
        assert count(CommandType.WORKPIECE_START) == 1
        assert count(CommandType.WORKPIECE_END) == 1
        assert count(CommandType.LAYER_END) == 1
        assert count(CommandType.JOB_END) == 1
        assert count(CommandType.MOVE_TO) == 1
        assert count(CommandType.LINE_TO) == 12


class TestFrameTrace:
    """cmd builds a moves-only trace and reads the corners back."""

    def test_rect_corners_form_closed_outline(self):
        assert _frame_rect_corners((10.0, 20.0, 30.0, 40.0)) == [
            (10.0, 20.0),
            (10.0, 40.0),
            (30.0, 40.0),
            (30.0, 20.0),
            (10.0, 20.0),
        ]

    def test_trace_is_moves_only(self):
        trace = _build_frame_trace(
            _frame_rect_corners((0.0, 0.0, 10.0, 10.0)), 1
        )

        assert all(
            trace.command_type(i) == CommandType.MOVE_TO
            for i in range(trace.len())
        )

    def test_trace_repeats_the_outline(self):
        trace = _build_frame_trace(
            _frame_rect_corners((0.0, 0.0, 10.0, 10.0)), 3
        )

        moves = sum(
            1
            for i in range(trace.len())
            if trace.command_type(i) == CommandType.MOVE_TO
        )
        assert moves == 15

    def test_trace_corners_read_back_in_order(self):
        trace = _build_frame_trace(
            _frame_rect_corners((0.0, 0.0, 10.0, 10.0)), 2
        )

        corners = _frame_trace_corners(trace, corner_count=5)

        assert corners == [
            (0.0, 0.0, None),
            (0.0, 10.0, None),
            (10.0, 10.0, None),
            (10.0, 0.0, None),
            (0.0, 0.0, None),
        ]


class TestFrameOverscan:
    """The frame traces the burned area, not the overscan margin."""

    @pytest.fixture
    def overscan_artifact(self, machine):
        """A job artifact whose ops carry overscan-style lead-out.

        The powered content spans x 10..30; a zero-power move extends
        the path to x 35, the way the overscan transformer does.
        """
        ops = Ops()
        ops.move_to(10, 10, 0)
        ops.set_power(0.8)
        ops.line_to(30, 10, 0)
        ops.set_power(0.0)
        ops.move_to(30, 10, 0)
        ops.line_to(35, 10, 0)
        encoded = encode_gcode(ops, machine, Doc())
        return JobArtifact(
            ops=ops,
            distance=ops.distance(),
            generation_id=1,
            encoded_output=encoded,
        )

    async def _run_and_capture_corners(
        self, machine_cmd, machine, artifact, mocker, include_overscan
    ):
        frame_mock = mocker.patch.object(
            machine.driver, "frame", new_callable=AsyncMock
        )
        await machine_cmd._run_frame_action(
            artifact,
            machine,
            on_progress=None,
            include_overscan=include_overscan,
        )
        await asyncio.sleep(0)
        assert frame_mock.await_count == 1
        await machine_cmd._editor.wait_until_settled()
        return frame_mock.await_args.args[0]

    @pytest.mark.asyncio
    async def test_frame_excludes_overscan_by_default(
        self, machine_cmd, doc_editor, machine, overscan_artifact, mocker
    ):
        corners = await self._run_and_capture_corners(
            machine_cmd,
            machine,
            overscan_artifact,
            mocker,
            include_overscan=False,
        )
        await doc_editor.wait_until_settled()

        xs = [corner[0] for corner in corners]
        assert min(xs) == pytest.approx(10.0)
        assert max(xs) == pytest.approx(30.0)

    @pytest.mark.asyncio
    async def test_frame_includes_overscan_when_requested(
        self, machine_cmd, doc_editor, machine, overscan_artifact, mocker
    ):
        corners = await self._run_and_capture_corners(
            machine_cmd,
            machine,
            overscan_artifact,
            mocker,
            include_overscan=True,
        )
        await doc_editor.wait_until_settled()

        xs = [corner[0] for corner in corners]
        assert min(xs) == pytest.approx(10.0)
        assert max(xs) == pytest.approx(35.0)

    def test_job_frame_rect_includes_full_rect_when_requested(self):
        ops = MagicMock(spec=["rect"])
        ops.rect.return_value = (0.0, 0.0, 50.0, 40.0)

        assert _job_frame_rect(ops, include_overscan=True) == (
            0.0,
            0.0,
            50.0,
            40.0,
        )
        ops.rect.assert_called_with()


class TestFrameAction:
    """The frame action hands the rectangle or the outline to the driver."""

    @staticmethod
    def _triangle_artifact(machine) -> JobArtifact:
        ops = Ops()
        ops.move_to(10, 10, 0)
        ops.set_power(0.8)
        ops.line_to(30, 10, 0)
        ops.line_to(20, 25, 0)
        ops.line_to(10, 10, 0)
        encoded = encode_gcode(ops, machine, Doc())
        return JobArtifact(
            ops=ops,
            distance=ops.distance(),
            generation_id=1,
            encoded_output=encoded,
        )

    async def _frame_corners(
        self, machine_cmd, machine, mocker, outline
    ) -> list[FrameCorner]:
        frame_mock = mocker.patch.object(
            machine.driver, "frame", new_callable=AsyncMock
        )
        await machine_cmd._run_frame_action(
            self._triangle_artifact(machine),
            machine,
            None,
            outline=outline,
        )
        await asyncio.sleep(0)
        assert frame_mock.await_count == 1
        return frame_mock.await_args.args[0]

    @pytest.mark.asyncio
    async def test_rectangle_by_default(self, machine_cmd, machine, mocker):
        corners = await self._frame_corners(
            machine_cmd, machine, mocker, outline=False
        )

        assert len(corners) == 5

    @pytest.mark.asyncio
    async def test_outline_follows_the_hull(
        self, machine_cmd, machine, mocker
    ):
        corners = await self._frame_corners(
            machine_cmd, machine, mocker, outline=True
        )

        assert len(corners) == 4
        assert corners[0] == corners[-1]

    @pytest.mark.asyncio
    async def test_outline_falls_back_to_rectangle_for_a_line(
        self, machine_cmd, machine, mocker
    ):
        ops = Ops()
        ops.move_to(10, 10, 0)
        ops.set_power(0.8)
        ops.line_to(30, 10, 0)
        artifact = JobArtifact(
            ops=ops,
            distance=ops.distance(),
            generation_id=1,
            encoded_output=encode_gcode(ops, machine, Doc()),
        )
        frame_mock = mocker.patch.object(
            machine.driver, "frame", new_callable=AsyncMock
        )

        await machine_cmd._run_frame_action(
            artifact, machine, None, outline=True
        )
        await asyncio.sleep(0)
        await machine_cmd._editor.wait_until_settled()

        corners = frame_mock.await_args.args[0]
        assert len(corners) == 5

    @pytest.mark.asyncio
    async def test_frame_job_without_job_notifies(
        self, machine_cmd, machine, mocker
    ):
        mocker.patch.object(
            machine_cmd._editor.pipeline,
            "can_generate_job",
            return_value=False,
        )
        start_job = mocker.patch.object(
            machine_cmd, "_start_job", new_callable=AsyncMock
        )
        notification_spy = MagicMock()
        machine_cmd._editor.notification_requested.connect(notification_spy)

        await machine_cmd.frame_job(machine)

        start_job.assert_not_awaited()
        notification_spy.assert_called_once()
        message = notification_spy.call_args.kwargs["message"]
        assert "nothing to frame" in message

        # The editor's initial rebuild can still be running when the
        # assertion above passes; let it finish so the strict teardown
        # check does not see it as a task that outlived the test.
        await machine_cmd._editor.wait_until_settled()


class TestDriverFrameDefault:
    """Driver.frame() falls back to an encoded job run."""

    @pytest.mark.asyncio
    async def test_frame_encodes_and_runs_the_opstream(
        self, machine, doc_editor, mocker
    ):
        run_spy = mocker.spy(machine.driver, "run")

        await machine.driver.frame(
            _frame_corners(), 6000, doc_editor.doc, power_fraction=0.5
        )

        run_spy.assert_called_once()
        encoded = run_spy.call_args.args[0]
        assert "F6000" in encoded.text
        assert "M3" in encoded.text
        await doc_editor.wait_until_settled()
