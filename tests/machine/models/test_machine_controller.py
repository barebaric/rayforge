"""
Tests for the MachineController class.

This module tests the MachineController which handles:
- Driver lifecycle management (connect/disconnect/shutdown)
- Command execution (jog, home, run_raw, etc.)
- Signal emissions for state changes

The MachineController is the logic layer that owns and manages the driver.
"""

import asyncio
import logging

import pytest

import rayforge.machine.driver as driver_module
from rayforge.machine.driver.driver import DriverSetupError
from rayforge.machine.driver.dummy import NoDeviceDriver
from rayforge.machine.models import controller as controller_module
from rayforge.machine.models.controller import MachineController
from rayforge.machine.models.machine import Machine
from rayforge.shared.tasker import task_mgr


class OptInDriver(NoDeviceDriver):
    """A driver that absorbs setup changes and stays alive."""

    def update_settings(self, **kwargs):
        self.accepted_args = kwargs
        return True


class OptOutDriver(NoDeviceDriver):
    """A driver that uses the default rebuild-on-change behavior."""


driver_module.register_driver(OptInDriver)
driver_module.register_driver(OptOutDriver)


async def wait_until_settled(task_mgr, timeout=2000):
    await asyncio.to_thread(task_mgr.wait_until_settled, timeout)


async def _wait_for_debounce(grace: float = 1.0) -> None:
    """Wait out a widened debounce window plus a settling grace."""
    await asyncio.sleep(controller_module._REBUILD_DEBOUNCE_SECONDS + grace)


@pytest.mark.usefixtures("lite_context")
class TestMachineController:
    """Test suite for the MachineController class."""

    def test_controller_initialization(self, lite_context):
        """Test that MachineController can be initialized."""
        machine = Machine(lite_context)
        lite_context.machine_mgr.add_machine(machine)
        controller = MachineController(
            machine, lite_context, task_mgr.schedule_on_main_thread
        )
        assert controller is not None
        assert controller.machine == machine
        assert controller.context == lite_context
        assert controller.driver is not None

    def test_controller_driver_property(self, lite_context):
        """Test that the controller has a driver property."""
        machine = Machine(lite_context)
        lite_context.machine_mgr.add_machine(machine)
        controller = machine.controller
        assert controller.driver is not None

    def test_controller_signals_exist(self, lite_context):
        """Test that controller has all required signals."""
        machine = Machine(lite_context)
        lite_context.machine_mgr.add_machine(machine)
        controller = machine.controller
        assert hasattr(controller, "connection_status_changed")
        assert hasattr(controller, "state_changed")
        assert hasattr(controller, "job_finished")
        assert hasattr(controller, "command_status_changed")
        assert hasattr(controller, "wcs_updated")


@pytest.mark.usefixtures("lite_context")
class TestDriverRebuildDebounce:
    """Rapid driver configuration changes must coalesce into a single
    rebuild so the transport is not torn down per keystroke."""

    @pytest.mark.asyncio
    async def test_set_driver_args_burst_rebuilds_once(
        self, machine, mocker, task_mgr, monkeypatch
    ):
        """Three changes in quick succession coalesce into one rebuild.

        The debounce window is widened for the test: the assertions
        below mean "these three calls are one burst", but the calls are
        three ordinary statements whose spacing depends on machine
        load. On a busy CI runner the default 0.3 s window can elapse
        between them, which is a correct rebuild, not a bug.
        """
        monkeypatch.setattr(
            controller_module, "_REBUILD_DEBOUNCE_SECONDS", 5.0
        )
        await wait_until_settled(task_mgr)
        machine.auto_connect = False
        rebuild_spy = mocker.spy(machine.controller, "rebuild_driver")

        machine.set_driver_args({"port": "/dev/one"})
        machine.set_driver_args({"port": "/dev/one-two"})
        machine.set_driver_args({"port": "/dev/one-two-three"})
        # Let the single surviving debounce fire.
        await _wait_for_debounce()

        assert rebuild_spy.call_count == 1
        assert machine.driver_args == {"port": "/dev/one-two-three"}

    @pytest.mark.asyncio
    async def test_set_driver_change_triggers_single_rebuild(
        self, machine, mocker, task_mgr
    ):
        from rayforge.machine.driver.dummy import NoDeviceDriver

        class TestDriver(NoDeviceDriver):
            pass

        await wait_until_settled(task_mgr)
        machine.auto_connect = False
        rebuild_spy = mocker.spy(machine.controller, "rebuild_driver")

        machine.set_driver(TestDriver, {"port": "/dev/null"})
        await wait_until_settled(task_mgr)

        assert rebuild_spy.call_count == 1
        assert machine.driver_name == "TestDriver"

    @pytest.mark.asyncio
    async def test_burst_rebuild_uses_latest_configuration(
        self, machine, mocker, task_mgr, monkeypatch
    ):
        """
        No superseded debounce may rebuild the driver, and the rebuild
        that survives a burst must see the final configuration, even
        when a superseded debounce was cancelled only after it started.

        The window is widened for the same reason as the test above:
        the three calls have to be one burst regardless of machine load.
        """
        monkeypatch.setattr(
            controller_module, "_REBUILD_DEBOUNCE_SECONDS", 5.0
        )
        await wait_until_settled(task_mgr)
        machine.auto_connect = False
        seen = []
        real_rebuild = machine.controller.rebuild_driver

        async def recording_rebuild(ctx=None):
            seen.append(dict(machine.driver_args))
            await real_rebuild(ctx)

        mocker.patch.object(
            machine.controller, "rebuild_driver", recording_rebuild
        )

        machine.set_driver_args({"port": "/dev/one"})
        machine.set_driver_args({"port": "/dev/one-two"})
        machine.set_driver_args({"port": "/dev/one-two-three"})
        await _wait_for_debounce()

        assert seen == [{"port": "/dev/one-two-three"}]


@pytest.mark.usefixtures("lite_context")
class TestRebuildFailureLogging:
    """Rebuild tasks must downgrade failures that indicate the device
    is not reachable or the driver cannot be set up to a warning
    instead of an unhandled task exception.

    rebuild_driver is patched rather than driven with a real driver,
    because the automatic connect after a rebuild skips NoDeviceDriver
    instances. Patching still verifies the wiring: a task that ran
    rebuild_driver directly would surface the exception as an unhandled
    task error and fail the last assertion.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exc",
        [
            ConnectionRefusedError("[Errno 111] Connect call failed"),
            DriverSetupError("Port must be configured."),
        ],
        ids=["refused", "setup"],
    )
    @pytest.mark.parametrize(
        "trigger",
        ["on-init", "on-change", "after-disconnect"],
    )
    async def test_rebuild_task_failure_logs_warning(
        self, trigger, exc, machine, task_mgr, caplog, mocker
    ):
        mocker.patch.object(
            MachineController,
            "rebuild_driver",
            side_effect=exc,
        )
        machine.auto_connect = True
        if trigger == "on-init":
            machine.driver_name = "OptOutDriver"
            machine.context.machine_mgr.get_controller(machine.id)
        elif trigger == "on-change":
            machine.set_driver(OptOutDriver, {"port": "/dev/null"})
        else:
            machine.context.machine_mgr.get_controller(machine.id)
            await machine.disconnect()
        await wait_until_settled(task_mgr, 5000)

        assert any(
            r.levelno == logging.WARNING
            and "Driver rebuild for machine" in r.getMessage()
            and machine.name in r.getMessage()
            for r in caplog.records
        )
        assert not any(
            "Unhandled exception in managed task" in r.getMessage()
            for r in caplog.records
        )


@pytest.mark.usefixtures("lite_context")
class TestUpdateSettingsOptIn:
    """A driver that absorbs setup changes via update_settings keeps
    running without being torn down; the default (opt-out) still
    requests a rebuild."""

    @pytest.mark.asyncio
    async def test_opt_in_driver_keeps_live_instance(self, machine, task_mgr):
        await wait_until_settled(task_mgr)
        machine.auto_connect = False
        machine.set_driver(OptInDriver, {"port": "/dev/old"})
        await wait_until_settled(task_mgr)
        live_driver = machine.driver

        machine.set_driver_args({"port": "/dev/new"})
        await wait_until_settled(task_mgr)

        assert live_driver.accepted_args == {"port": "/dev/new"}
        assert machine.driver is live_driver
        assert machine.driver_args == {"port": "/dev/new"}

    @pytest.mark.asyncio
    async def test_opt_out_driver_is_rebuilt(self, machine, task_mgr):
        await wait_until_settled(task_mgr)
        machine.auto_connect = False
        machine.set_driver(OptOutDriver, {"port": "/dev/old"})
        await wait_until_settled(task_mgr)
        live_driver = machine.driver

        machine.set_driver_args({"port": "/dev/new"})
        await wait_until_settled(task_mgr)

        assert machine.driver is not live_driver

    @pytest.mark.asyncio
    async def test_opt_in_driver_is_rebuilt_after_disconnect(
        self, machine, task_mgr
    ):
        await wait_until_settled(task_mgr)
        machine.auto_connect = False
        machine.set_driver(OptInDriver, {"port": "/dev/old"})
        await wait_until_settled(task_mgr)
        cleaned_driver = machine.driver

        await machine.disconnect()
        await wait_until_settled(task_mgr)

        assert machine.driver is not cleaned_driver
        assert not hasattr(cleaned_driver, "accepted_args")
        assert machine.driver.did_setup


class WcsDriver(NoDeviceDriver):
    """A driver whose WCS names are not raw commands."""

    selected: str | None = None
    raw: tuple[str, ...] = ()

    async def select_wcs(self, wcs):
        self.selected = wcs

    async def read_parser_state(self):
        return self.selected

    async def run_raw(self, machine_code):
        self.raw = (*self.raw, machine_code)


driver_module.register_driver(WcsDriver)


@pytest.mark.usefixtures("lite_context")
class TestSwitchActiveWcs:
    """A WCS switch goes through the driver's select_wcs()."""

    @pytest.mark.asyncio
    async def test_switch_uses_select_wcs(self, machine, mocker, task_mgr):
        await wait_until_settled(task_mgr)
        machine.auto_connect = False
        machine.set_driver(WcsDriver, {})
        await wait_until_settled(task_mgr)
        mocker.patch.object(machine, "is_connected", return_value=True)

        await machine.switch_active_wcs("CURRENT")

        assert machine.driver.selected == "CURRENT"
        assert machine.driver.raw == ()
        assert machine.active_wcs == "CURRENT"
        assert machine.controller._confirmed_active_wcs == "CURRENT"

    @pytest.mark.asyncio
    async def test_default_select_wcs_sends_raw_command(self, machine, mocker):
        driver = NoDeviceDriver(machine.context, machine)
        run_raw = mocker.patch.object(driver, "run_raw")

        await driver.select_wcs("G55")

        run_raw.assert_awaited_once_with("G55")
