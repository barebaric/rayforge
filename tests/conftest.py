# flake8: noqa: E402
import multiprocessing
import os
import sys
import tempfile
import time
from pathlib import Path

# MUST be set before any rayforge imports to isolate config directories.
# Each xdist worker gets its own directory so parallel runs never share or
# delete each other's configuration state.
_XDIST_WORKER = os.environ.get("PYTEST_XDIST_WORKER", "local")
_TEST_TIMING = os.environ.get("RAYFORGE_TEST_TIMING")
_TEST_CONFIG_DIR = (
    Path(tempfile.gettempdir()) / f"rayforge_test_config_{_XDIST_WORKER}"
)
os.environ["RAYFORGE_CONFIG_DIR"] = str(_TEST_CONFIG_DIR)

try:
    import gi

    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Graphene", "1.0")
    gi.require_version("Adw", "1")
    gi.require_version("Pango", "1.0")
    gi.require_version("PangoCairo", "1.0")
except ValueError:
    pass

import asyncio
import gc
import logging
from collections.abc import AsyncGenerator
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
import pytest_asyncio

from rayforge import context as rayforge_context
from rayforge.shared.tasker.progress import ProgressContext
from rayforge.shared.tasker.task import Task
from rayforge.worker_init import initialize_worker


class PyvipsLogFilter(logging.Filter):
    """Filter to suppress spammy pyvips debug messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name.startswith("pyvips"):
            return record.levelno >= logging.WARNING
        if record.name == "VipsObject":
            return record.levelno >= logging.WARNING
        return True


logger = logging.getLogger(__name__)


def _write_test_timing(label: str, seconds: float):
    """Records a fixture phase for the CI log when timing is enabled."""
    try:
        timings = Path(".test-timings")
        timings.mkdir(exist_ok=True)
        path = timings / f"{_XDIST_WORKER}.log"
        with path.open("a", encoding="utf-8") as f:
            f.write(f"{label} {seconds:.2f}\n")
    except OSError:
        pass


def pytest_configure(config):
    """
    Configure test-only components.
    This hook is called early in the pytest process after initial imports.
    """
    if sys.platform.startswith("linux"):
        multiprocessing.set_start_method("spawn", force=True)

    os.environ["RAYFORGE_NO_USAGE_TRACKING"] = "1"

    pyvips_loggers = [
        "pyvips",
        "pyvips.vobject",
        "pyvips.voperation",
        "pyvips.error",
    ]
    for name in pyvips_loggers:
        pyvips_logger = logging.getLogger(name)
        pyvips_logger.setLevel(logging.WARNING)
        pyvips_logger.propagate = False
        pyvips_logger.handlers = []

    logging.getLogger().addFilter(PyvipsLogFilter())

    # Ensure test config directory exists and is clean
    if _TEST_CONFIG_DIR.exists():
        import shutil

        shutil.rmtree(_TEST_CONFIG_DIR, ignore_errors=True)
    _TEST_CONFIG_DIR.mkdir(parents=True, exist_ok=True)


def pytest_unconfigure(config):
    """Clean up test config directory after all tests complete."""
    if _TEST_CONFIG_DIR.exists():
        import shutil

        shutil.rmtree(_TEST_CONFIG_DIR, ignore_errors=True)


if TYPE_CHECKING:
    from rayforge.machine.models.machine import Machine


def _test_worker_initializer(shared_state: dict):
    """
    A top-level, picklable worker initializer for the test environment.
    This patches GLib.idle_add inside the worker process to prevent deadlocks.
    """
    fail_msg = (
        "A call to GLib.idle_add() was detected within a worker during tests. "
        "This is forbidden as it can cause deadlocks. All main-thread "
        "callbacks should be routed through the test-aware TaskManager "
        "scheduler."
    )

    # This patch runs *inside the new worker process*
    # after it starts, but before the application's real initializer runs.
    with (
        patch(
            "gi.repository.GLib.idle_add",
            side_effect=lambda *args, **kwargs: pytest.fail(fail_msg),
        ),
        patch(
            "rayforge.shared.util.glib.idle_add",
            side_effect=lambda *args, **kwargs: pytest.fail(
                "GLib.idle_add called from within a worker process."
            ),
        ),
    ):
        # Now call the application's real initializer.
        initialize_worker(shared_state)


@pytest.fixture(scope="function", autouse=True)
def block_glib_event_loop(request):
    """
    Session-wide, autouse fixture to patch GLib event loop functions
    BEFORE any application modules are imported by tests. This is critical
    to prevent tests from deadlocking or interacting with a non-existent
    GTK main loop.

    This uses unittest.mock.patch directly because the standard `mocker`
    fixture is function-scoped and cannot be used in a session-scoped fixture.

    This patch is SKIPPED for tests marked with 'ui'.
    """
    # Conditionally apply the patch. If the 'ui' marker is present on the
    # test, we do not apply the patch, as UI tests require GLib.idle_add.
    if "ui" in request.keywords:
        yield
        return

    fail_msg = (
        "A call to GLib.idle_add() was detected during backend tests. "
        "This is forbidden as it can cause deadlocks. All main-thread "
        "callbacks should be routed through the test-aware TaskManager "
        "scheduler."
    )

    # Using `patch` as a context manager. It will be active during the `yield`.
    with (
        patch(
            "gi.repository.GLib.idle_add",
            side_effect=lambda *args, **kwargs: pytest.fail(fail_msg),
        ),
        patch(
            "rayforge.shared.util.glib.idle_add",
            side_effect=lambda *args, **kwargs: pytest.fail(fail_msg),
        ),
    ):
        # The test session runs here, with the patches active.
        yield


@pytest.fixture(autouse=True)
def clean_context_singleton():
    """
    Ensures the RayforgeContext singleton is completely shut down and reset
    after each test.

    This fixture is synchronous to be compatible with both sync and async
    tests. It intelligently runs the async shutdown() method using the
    appropriate mechanism.
    """
    # Yield control to the test to execute
    yield

    # Teardown: This code runs after the test has finished
    instance = rayforge_context._context_instance
    if not instance:
        # If no context was created during the test, there's nothing to do.
        return

    # Now, we need to run an async function (instance.shutdown) from a
    # synchronous context (the fixture teardown). We must handle two cases:
    # 1. The test was async: An event loop is already running.
    # 2. The test was sync: No event loop is running.

    try:
        loop = asyncio.get_running_loop()
        # Case 1: An event loop is running (the test was async).
        # We run our async shutdown within this existing loop.
        if not loop.is_closed():
            loop.run_until_complete(instance.shutdown())
        else:
            # The loop was closed by the test, so we must start a new one.
            asyncio.run(instance.shutdown())
    except RuntimeError:
        # Case 2: No event loop is running (the test was sync).
        # We can safely use asyncio.run() to create a new, temporary
        # event loop just for our shutdown task.
        asyncio.run(instance.shutdown())

    # Finally, reset the global singleton variable so the next test
    # starts with a completely fresh context.
    rayforge_context._context_instance = None

    gc.collect()


@pytest_asyncio.fixture(scope="function")
async def task_mgr():
    """
    Provides a test-isolated TaskManager for ASYNC tests, configured to
    bridge its callbacks to the asyncio event loop.
    """
    from rayforge.shared.tasker.manager import TaskManager

    main_loop = asyncio.get_running_loop()

    def asyncio_scheduler(callback, *args, **kwargs):
        if not main_loop.is_closed():
            main_loop.call_soon_threadsafe(partial(callback, *args, **kwargs))

    tm = TaskManager(
        main_thread_scheduler=asyncio_scheduler,
        worker_initializer=_test_worker_initializer,
    )

    yield tm
    if tm.has_tasks():
        pytest.fail("Task manager still has tasks at end of test.")
    tm.shutdown()


@pytest_asyncio.fixture(scope="function")
async def context_initializer(tmp_path, task_mgr, monkeypatch):
    """
    A fixture that initializes the application context.
    """
    from rayforge import config
    from rayforge import context as context_module
    from rayforge.context import get_context
    from rayforge.machine.driver.dummy import NoDeviceDriver
    from rayforge.shared import tasker

    # 1. Isolate test configuration files
    temp_config_dir = tmp_path / "config"
    temp_dialect_dir = temp_config_dir / "dialects"
    temp_machine_dir = temp_config_dir / "machines"
    temp_addons_dir = temp_config_dir / "addons"
    monkeypatch.setattr(config, "CONFIG_DIR", temp_config_dir)
    monkeypatch.setattr(config, "DIALECT_DIR", temp_dialect_dir)
    monkeypatch.setattr(config, "MACHINE_DIR", temp_machine_dir)
    monkeypatch.setattr(config, "ADDONS_DIR", temp_addons_dir)
    monkeypatch.setattr(config, "CONFIG_FILE", temp_config_dir / "config.yaml")
    monkeypatch.setattr(config, "AI_CONFIG_FILE", temp_config_dir / "ai.yaml")

    # 2. Patch the global task_mgr proxy to use our test-isolated instance.
    monkeypatch.setattr(tasker.task_mgr, "_instance", task_mgr)
    monkeypatch.setattr(NoDeviceDriver, "simulation_step_delay_s", 0.0)

    # 3. Get the context and configure for headless mode
    context = get_context()
    context._headless = True

    # 4. Access addon_mgr to trigger lazy loading.
    _ = context.addon_mgr

    yield context

    # 4. Teardown: shutdown and fully reset the context singleton and globals
    # This is crucial for test isolation. Give tasks that were still winding
    # down when the test finished a chance to complete (parallel workers can
    # delay them), but still fail if they never settle.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 2.0
    while task_mgr.has_tasks() and loop.time() < deadline:
        await asyncio.sleep(0.01)
    if task_mgr.has_tasks():
        pytest.fail("Task manager still has tasks at end of test.")

    await context.shutdown()
    context_module._context_instance = None

    # 5. Clean up config file to prevent errors in subsequent tests
    config_file = temp_config_dir / "config.yaml"
    if config_file.exists():
        config_file.unlink()


@pytest.fixture
def contour_step_class(context_initializer):
    """Get ContourStep class from registry after addons are loaded."""
    from rayforge.core.step_registry import step_registry

    return step_registry.get("ContourStep")


@pytest.fixture
def engrave_step_class(context_initializer):
    """Get EngraveStep class from registry after addons are loaded."""
    from rayforge.core.step_registry import step_registry

    return step_registry.get("EngraveStep")


@pytest.fixture(scope="function")
def lite_context(tmp_path, task_mgr, monkeypatch):
    """
    A lightweight context fixture for tests that only need the
    MachineManager without cameras, materials, recipes, or addons.
    Much faster than the full context_initializer.
    """
    from rayforge import config
    from rayforge import context as context_module
    from rayforge.context import get_context
    from rayforge.machine.driver.dummy import NoDeviceDriver
    from rayforge.machine.models.dialect_manager import DialectManager
    from rayforge.shared import tasker

    temp_config_dir = tmp_path / "config"
    temp_dialect_dir = temp_config_dir / "dialects"
    temp_machine_dir = temp_config_dir / "machines"
    monkeypatch.setattr(config, "CONFIG_DIR", temp_config_dir)
    monkeypatch.setattr(config, "DIALECT_DIR", temp_dialect_dir)
    monkeypatch.setattr(config, "MACHINE_DIR", temp_machine_dir)

    monkeypatch.setattr(tasker.task_mgr, "_instance", task_mgr)
    monkeypatch.setattr(NoDeviceDriver, "simulation_step_delay_s", 0.0)

    context = get_context()
    context.initialize_lite_context(temp_machine_dir)
    context._dialect_mgr = DialectManager(temp_dialect_dir)
    yield context

    if task_mgr.has_tasks():
        pytest.fail("Task manager still has tasks at end of test.")
    context_module._context_instance = None


@pytest_asyncio.fixture
async def machine(lite_context) -> AsyncGenerator["Machine", None]:
    """
    Provides a fresh, test-isolated Machine instance with automatic async
    teardown.
    """
    from rayforge.machine.models.machine import Machine

    m = Machine(lite_context)
    lite_context.machine_mgr.add_machine(m)
    yield m
    await m.shutdown()


@pytest.fixture
def sync_machine(lite_context):
    """
    Synchronous Machine fixture for pure math tests.
    No async setup/teardown - much faster for simple tests.
    """
    from rayforge.machine.models.machine import Machine

    m = Machine(lite_context)
    lite_context.machine_mgr.add_machine(m)
    yield m


class MockDialectManager:
    """Minimal mock for dialect manager."""

    def __init__(self):
        from blinker import Signal

        from rayforge.machine.models.dialect import GRBL_DIALECT

        self.dialects_changed = Signal()
        self._registry = {GRBL_DIALECT.uid.lower(): GRBL_DIALECT}

    def get(self, uid):
        return self._registry.get(uid.lower())

    def get_all(self):
        return list(self._registry.values())

    def register(self, dialect):
        self._registry[dialect.uid.lower()] = dialect


@pytest.fixture
def isolated_context():
    """
    Ultra-lightweight isolated context for pure math tests.
    No file system operations at all.
    """
    from unittest.mock import MagicMock

    driver = MagicMock()
    driver.supports_pwm.return_value = False
    driver.get_pwm_params.return_value = None

    context = MagicMock()
    context.dialect_mgr = MockDialectManager()
    context.machine_mgr = MagicMock()
    context.machine_mgr.get_controller = MagicMock(
        return_value=MagicMock(driver=driver)
    )
    yield context


@pytest.fixture
def isolated_machine(isolated_context):
    """
    Ultra-fast Machine fixture using isolated_context.
    For pure math tests only - no async, no file system.
    """
    from rayforge.machine.models.machine import Machine

    m = Machine(isolated_context)
    isolated_context.machine_mgr.add_machine(m)
    yield m


@pytest.fixture
def test_machine_and_config(context_initializer):
    """
    Sets up a well-defined test machine and sets it as the active config
    using the real application mechanisms. This replaces manual mocking.
    """
    from rayforge.machine.models.machine import Laser, Machine

    context = context_initializer
    test_laser = Laser()
    test_laser.max_power = 1000
    test_machine = Machine(context_initializer)
    test_machine.set_axis_extents(200, 150)
    test_machine.max_cut_speed = 5000
    test_machine.max_travel_speed = 10000
    test_machine.heads.clear()
    test_machine.add_head(test_laser)

    # Use the real managers from the context to set up the state
    context.machine_mgr.machines.clear()
    context.machine_mgr.add_machine(test_machine)
    context.config.set_machine(test_machine)

    yield test_machine, context.config


@pytest.fixture(scope="function")
def ui_task_mgr():
    """
    Provides a test-isolated TaskManager for SYNC UI tests. It uses
    the idle_add wrapper to safely communicate with the main GTK thread.
    """
    from rayforge.shared.tasker.manager import TaskManager
    from rayforge.shared.util.glib import idle_add

    started = time.monotonic()
    tm = TaskManager(main_thread_scheduler=idle_add)
    if _TEST_TIMING:
        elapsed = time.monotonic() - started
        logger.info("ui_task_mgr setup: %.2fs", elapsed)
        _write_test_timing("ui_task_mgr", elapsed)
    yield tm
    if tm.has_tasks():
        logger.warning(
            "Task manager still has tasks at end of test. Shutting down."
        )
    tm.shutdown()


@pytest.fixture(scope="function")
def ui_context_initializer(tmp_path, monkeypatch, ui_task_mgr):
    """
    A SYNCHRONOUS context initializer for UI tests. It uses the GLib-based
    `ui_task_mgr`.
    """
    from rayforge import config
    from rayforge import context as context_module
    from rayforge.context import get_context
    from rayforge.shared import tasker

    # fsync is very slow on Windows CI; tests do not need crash durability.
    monkeypatch.setattr(os, "fsync", lambda fd: None)

    temp_config_dir = tmp_path / "config"
    temp_dialect_dir = temp_config_dir / "dialects"
    temp_machine_dir = temp_config_dir / "machines"
    temp_addons_dir = temp_config_dir / "addons"
    monkeypatch.setattr(config, "CONFIG_DIR", temp_config_dir)
    monkeypatch.setattr(config, "DIALECT_DIR", temp_dialect_dir)
    monkeypatch.setattr(config, "MACHINE_DIR", temp_machine_dir)
    monkeypatch.setattr(config, "ADDONS_DIR", temp_addons_dir)
    monkeypatch.setattr(config, "CONFIG_FILE", temp_config_dir / "config.yaml")
    monkeypatch.setattr(config, "AI_CONFIG_FILE", temp_config_dir / "ai.yaml")
    monkeypatch.setattr(tasker.task_mgr, "_instance", ui_task_mgr)

    started = time.monotonic()
    context = get_context()

    # Trigger addon loading. task_mgr is passed at construction time
    # via the global proxy, so the manifest is built automatically.
    _ = context.addon_mgr

    if _TEST_TIMING:
        elapsed = time.monotonic() - started
        logger.info("ui_context_initializer setup: %.2fs", elapsed)
        _write_test_timing("ui_context_initializer", elapsed)

    yield context

    asyncio.run(context.shutdown())
    context_module._context_instance = None


@pytest.fixture
def mock_machine():
    """
    Provides a mock Machine instance for tests that don't need a full context.
    """
    from rayforge.machine.models.machine import Machine

    mock_machine = MagicMock(spec=Machine)
    mock_machine.axis_extents = (200, 150)
    mock_machine.max_cut_speed = 5000
    mock_machine.max_travel_speed = 10000
    return mock_machine


@pytest.fixture
def mock_artifact_store():
    """
    Provides a mock ArtifactStore instance for tests.
    """
    from rayforge.pipeline.artifact.store import ArtifactStore

    mock_store = MagicMock(spec=ArtifactStore)
    return mock_store


@pytest.fixture
def mock_task_mgr():
    """
    Provides a synchronous mock TaskManager for pipeline tests.

    This mock executes all callbacks immediately and synchronously,
    eliminating async complexity in tests. It tracks created tasks
    and supports the full TaskManager interface used by Pipeline.
    """

    class MockTask:
        def __init__(self, target, args, kwargs, returned_task_obj):
            self.target = target
            self.args = args
            self.kwargs = kwargs
            self.when_done = kwargs.get("when_done")
            self.when_event = kwargs.get("when_event")
            self.key = kwargs.get("key")
            self.returned_task_obj = returned_task_obj
            self._event_queue = []

        def queue_event(self, task_obj, event_name, event_data):
            self._event_queue.append((task_obj, event_name, event_data))

        def process_queued_events(self):
            for task_obj, event_name, event_data in self._event_queue:
                if self.when_event:
                    self.when_event(task_obj, event_name, event_data)
            self._event_queue.clear()

    created_tasks = []
    all_tasks = []
    cancelled_keys = set()

    def run_process_impl(target_func, *args, **kwargs):
        mock_task = MagicMock(spec=Task)
        mock_task.key = kwargs.get("key")
        mock_task.id = id(mock_task)
        mock_task._cancelled = False

        def is_running():
            return not mock_task._cancelled

        mock_task.is_running = is_running

        task = MockTask(target_func, args, kwargs, mock_task)
        created_tasks.append(task)
        all_tasks.append(task)
        return mock_task

    def get_task_impl(task_key):
        for task in all_tasks:
            if task.key == task_key:
                return task.returned_task_obj
        return None

    def cancel_task_impl(task_key):
        cancelled_keys.add(task_key)
        for task in all_tasks:
            if task.key == task_key:
                task.returned_task_obj._cancelled = True
                task.returned_task_obj.is_running.return_value = False
                task.returned_task_obj.get_status.return_value = "canceled"

    def schedule_on_main_thread_impl(callback, *args, **kwargs):
        callback(*args, **kwargs)

    def schedule_delayed_impl(delay_ms, callback, *args, **kwargs):
        callback(*args, **kwargs)
        future = MagicMock()
        future.cancel = MagicMock()
        return future

    def run_thread_impl(func, *args, key=None, when_done=None, **kwargs):
        func(*args, **kwargs)
        if when_done:
            when_done(None)

    def has_tasks_impl():
        return len(created_tasks) > 0

    mock_mgr = MagicMock()
    mock_mgr.run_process = MagicMock(side_effect=run_process_impl)
    mock_mgr.get_task = MagicMock(side_effect=get_task_impl)
    mock_mgr.cancel_task = MagicMock(side_effect=cancel_task_impl)
    mock_mgr.schedule_on_main_thread = MagicMock(
        side_effect=schedule_on_main_thread_impl
    )
    mock_mgr.schedule_delayed_on_main_thread = MagicMock(
        side_effect=schedule_delayed_impl
    )
    mock_mgr.run_thread = MagicMock(side_effect=run_thread_impl)
    mock_mgr.has_tasks = MagicMock(side_effect=has_tasks_impl)
    mock_mgr.created_tasks = created_tasks
    return mock_mgr


@pytest.fixture
def zero_debounce_delay(monkeypatch):
    """
    Sets the pipeline's debouncing delay to 0ms for testing.

    Use with autouse=True in test files that need synchronous reconciliation:
        @pytest.fixture(autouse=True)
        def _zero_debounce_delay(zero_debounce_delay):
            pass
    """
    monkeypatch.setattr(
        "rayforge.pipeline.intent_controller.REBUILD_DEBOUNCE_MS", 0
    )


@pytest_asyncio.fixture
async def doc_editor(task_mgr, context_initializer):
    """
    Provides a DocEditor instance with proper cleanup.
    """
    from rayforge.doceditor.editor import DocEditor

    editor = DocEditor(task_manager=task_mgr, context=context_initializer)
    yield editor
    editor.cleanup()


@pytest.fixture
def mock_progress_context():
    """
    Provides a mock ProgressContext for testing compute functions.

    This mock tracks all progress and message calls for verification.
    Allows testing cancellation by setting is_cancelled = True.
    """

    class _SimpleMockProgressContext:
        def __init__(self):
            self.progress_calls: list[tuple[float, str]] = []
            self.message_calls: list[str] = []
            self._is_cancelled = False
            self._total = 1.0
            self._sub_contexts: list[_SimpleMockProgressContext] = []

        def is_cancelled(self) -> bool:
            return self._is_cancelled

        def set_progress(self, progress: float) -> None:
            normalized = (
                progress / self._total if self._total > 0 else progress
            )
            self.progress_calls.append((normalized, ""))

        def set_message(self, message: str) -> None:
            self.message_calls.append(message)

        def set_total(self, total: float) -> None:
            if total <= 0:
                self._total = 1.0
            else:
                self._total = float(total)

        def sub_context(
            self,
            base_progress: float,
            progress_range: float,
            total: float = 1.0,
        ) -> "_SimpleMockProgressContext":
            sub_ctx = _SimpleMockProgressContext()
            sub_ctx._total = total
            self._sub_contexts.append(sub_ctx)
            return sub_ctx

        def flush(self) -> None:
            pass

    return _SimpleMockProgressContext()


class MockProgressContext(ProgressContext):
    """Unified mock ProgressContext for testing.

    This class provides a comprehensive mock implementation that tracks all
    progress-related calls for verification in tests. It extends
    ProgressContext and provides cancellation control.

    Attributes:
        progress_calls: List of normalized progress values reported.
        message_calls: List of messages set via set_message().
        total_calls: List of total values set via set_total().
        flush_calls: Number of times flush() was called.
        sub_contexts: List of sub-contexts created via sub_context().
        _cancelled: Internal cancellation state.
    """

    def __init__(self, cancelled: bool = False):
        """Initialize the mock progress context.

        Args:
            cancelled: Initial cancellation state.
        """
        self._inner = _MockProgressContextImpl(cancelled)
        super().__init__(base_progress=0.0, progress_range=1.0, total=1.0)
        # Clear initialization call from parent constructor
        self._inner.total_calls.clear()

    def is_cancelled(self) -> bool:
        """Check if the operation has been cancelled."""
        return self._inner.is_cancelled()

    def set_progress(self, progress: float) -> None:
        """Set progress as an absolute value."""
        self._inner.set_progress(progress)

    def set_message(self, message: str) -> None:
        """Set a descriptive status message."""
        self._inner.set_message(message)

    def set_total(self, total: float) -> None:
        """Set the total value for progress normalization."""
        self._inner.set_total(total)

    def sub_context(
        self,
        base_progress: float,
        progress_range: float,
        total: float,
    ) -> "MockProgressContext":
        """Create a sub-context for hierarchical progress reporting."""
        inner_sub = self._inner.sub_context(
            base_progress, progress_range, total
        )
        wrapper = MockProgressContext(
            cancelled=inner_sub._progress_context._cancelled
        )
        wrapper._inner = inner_sub
        return wrapper

    def flush(self) -> None:
        """Immediately send any pending updates."""
        self._inner.flush()

    def set_cancelled(self, cancelled: bool) -> None:
        """Helper to change cancellation state during tests."""
        self._inner.set_cancelled(cancelled)

    def _report_normalized_progress(self, progress: float) -> None:
        """Report a normalized progress value."""

    def _create_sub_context(
        self,
        base_progress: float,
        progress_range: float,
        total: float,
    ) -> "ProgressContext":
        """Factory method for creating sub-contexts."""
        inner_sub = self._inner.sub_context(
            base_progress, progress_range, total
        )
        wrapper = MockProgressContext(
            cancelled=inner_sub._progress_context._cancelled
        )
        wrapper._inner = inner_sub
        return wrapper

    @property
    def progress_calls(self) -> list[float]:
        """Get list of normalized progress values."""
        return self._inner.progress_calls

    @property
    def message_calls(self) -> list[str]:
        """Get list of messages."""
        return self._inner.message_calls

    @property
    def total_calls(self) -> list[float]:
        """Get list of total values."""
        return self._inner.total_calls

    @property
    def flush_calls(self) -> int:
        """Get number of flush calls."""
        return self._inner.flush_calls

    @property
    def sub_contexts(self) -> list["_MockProgressContextImpl"]:
        """Get list of sub-contexts."""
        return self._inner.sub_contexts


class _MockProgressContextImpl:
    """Internal implementation of MockProgressContext.

    This class extends ProgressContext and provides the actual tracking
    functionality. The outer MockProgressContext wraps this to provide
    a cleaner interface and return wrapped sub-contexts.
    """

    def __init__(self, cancelled: bool = False):
        """Initialize the mock progress context implementation.

        Args:
            cancelled: Initial cancellation state.
        """
        self._progress_context = _InnerMockProgressContext(cancelled=cancelled)
        self.progress_calls: list[float] = []
        self.message_calls: list[str] = []
        self.total_calls: list[float] = []
        self.flush_calls: int = 0
        self.sub_contexts: list[_MockProgressContextImpl] = []

    def is_cancelled(self) -> bool:
        """Check if the operation has been cancelled."""
        return self._progress_context.is_cancelled()

    def set_progress(self, progress: float) -> None:
        """Set progress as an absolute value."""
        self._progress_context.set_progress(progress)

    def set_message(self, message: str) -> None:
        """Set a descriptive status message."""
        self.message_calls.append(message)
        self._progress_context.set_message(message)

    def set_total(self, total: float) -> None:
        """Set the total value for progress normalization."""
        self.total_calls.append(total)
        self._progress_context.set_total(total)

    def sub_context(
        self,
        base_progress: float,
        progress_range: float,
        total: float,
    ) -> "_MockProgressContextImpl":
        """Create a sub-context for hierarchical progress reporting."""
        inner_sub = self._progress_context.sub_context(
            base_progress, progress_range, total
        )
        wrapper = _MockProgressContextImpl(cancelled=inner_sub._cancelled)
        wrapper._progress_context = inner_sub
        self.sub_contexts.append(wrapper)
        return wrapper

    def flush(self) -> None:
        """Immediately send any pending updates."""
        self.flush_calls += 1
        self._progress_context.flush()

    def set_cancelled(self, cancelled: bool) -> None:
        """Helper to change cancellation state during tests."""
        self._progress_context.set_cancelled(cancelled)


class _InnerMockProgressContext:
    """Inner class that extends ProgressContext.

    This class implements the ProgressContext abstract methods and
    delegates to the wrapper for tracking.
    """

    def __init__(self, cancelled: bool = False):
        """Initialize the inner mock progress context.

        Args:
            cancelled: Initial cancellation state.
        """
        self._cancelled = cancelled
        self._wrapper: _MockProgressContextImpl | None = None
        self._base = 0.0
        self._range = 1.0
        self._total = 1.0

    def set_wrapper(self, wrapper: "_MockProgressContextImpl") -> None:
        """Set the wrapper for tracking calls."""
        self._wrapper = wrapper

    def is_cancelled(self) -> bool:
        """Check if the operation has been cancelled."""
        return self._cancelled

    def set_cancelled(self, cancelled: bool) -> None:
        """Helper to change cancellation state during tests."""
        self._cancelled = cancelled

    def set_progress(self, progress: float) -> None:
        """Set progress as an absolute value."""
        normalized = progress / self._total if self._total > 0 else progress
        if self._wrapper:
            self._wrapper.progress_calls.append(normalized)

    def set_message(self, message: str) -> None:
        """Set a descriptive status message."""

    def flush(self) -> None:
        """Immediately send any pending updates."""

    def set_total(self, total: float) -> None:
        """Set the total value for progress normalization."""
        if total <= 0:
            self._total = 1.0
        else:
            self._total = float(total)

    def sub_context(
        self,
        base_progress: float,
        progress_range: float,
        total: float,
    ) -> "_InnerMockProgressContext":
        """Create a sub-context for hierarchical progress reporting."""
        return self._create_sub_context(base_progress, progress_range, total)

    def _report_normalized_progress(self, progress: float) -> None:
        """Report a normalized progress value."""

    def _create_sub_context(
        self,
        base_progress: float,
        progress_range: float,
        total: float,
    ) -> "_InnerMockProgressContext":
        """Factory method for creating sub-contexts."""
        sub_ctx = _InnerMockProgressContext(cancelled=self._cancelled)
        sub_ctx._base = base_progress
        sub_ctx._range = progress_range
        sub_ctx._total = total
        return sub_ctx


@pytest.fixture
def adopting_mock_proxy():
    """
    Creates a mock ExecutionContextProxy that returns True for
    send_event_and_wait.
    """
    from unittest.mock import MagicMock

    proxy = MagicMock()
    proxy.send_event_and_wait.return_value = True
    return proxy


@pytest.fixture
def mock_progress_context_v2():
    """Provides the unified MockProgressContext for testing.

    This fixture returns a new MockProgressContext instance that tracks
    all progress-related calls for verification in tests.
    """
    ctx = MockProgressContext()
    ctx._inner._progress_context.set_wrapper(ctx._inner)
    for sub in ctx._inner.sub_contexts:
        sub._progress_context.set_wrapper(sub)
    return ctx


@pytest.fixture
def get_transformer(context_initializer):
    """Get a transformer class from the registry.

    Requires context_initializer to ensure addons are loaded.

    Usage:
        def test_something(get_transformer):
            Smooth = get_transformer("Smooth")
            transformer = Smooth()
    """
    from rayforge.pipeline.transformer.registry import transformer_registry

    def _get(name: str):
        cls = transformer_registry.get(name)
        if cls is None:
            raise RuntimeError(f"Required transformer '{name}' not available")
        return cls

    return _get
