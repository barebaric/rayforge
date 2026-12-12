"""UI fixtures for the MCP settings-page tests."""

import asyncio
import logging

import pytest

from rayforge import config as config_module
from rayforge import context as context_module
from rayforge.context import get_context
from rayforge.shared import tasker
from rayforge.shared.tasker.manager import TaskManager
from rayforge.shared.util.glib import idle_add

logger = logging.getLogger(__name__)


@pytest.fixture
def ui_task_mgr():
    tm = TaskManager(main_thread_scheduler=idle_add)
    yield tm
    if tm.has_tasks():
        logger.warning("Task manager had pending tasks at teardown.")
    tm.shutdown()


@pytest.fixture
def ui_context(ui_task_mgr, monkeypatch, tmp_path):
    temp_config_dir = tmp_path / "config"
    temp_machine_dir = temp_config_dir / "machines"
    temp_addons_dir = temp_config_dir / "addons"
    monkeypatch.setattr(config_module, "CONFIG_DIR", temp_config_dir)
    monkeypatch.setattr(config_module, "MACHINE_DIR", temp_machine_dir)
    monkeypatch.setattr(config_module, "ADDONS_DIR", temp_addons_dir)
    monkeypatch.setattr(
        config_module, "ADDON_DATA_DIR", temp_config_dir / "addon_data"
    )
    monkeypatch.delenv("RAYFORGE_MCP_HOST", raising=False)
    monkeypatch.delenv("RAYFORGE_MCP_PORT", raising=False)
    monkeypatch.setattr(tasker.task_mgr, "_instance", ui_task_mgr)

    context = get_context()
    yield context

    asyncio.run(context.shutdown())
    context_module._context_instance = None
