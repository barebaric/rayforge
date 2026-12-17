"""Shared fixtures for the core API layer tests."""

import pytest
import pytest_asyncio

from rayforge.core.api import ApiContext, ApiRegistry
from rayforge.core.api.builtin import register_builtin_apis
from rayforge.doceditor.editor import DocEditor


@pytest.fixture
def api_registry():
    """A registry with only the built-in API versions."""
    registry = ApiRegistry()
    register_builtin_apis(registry)
    return registry


@pytest_asyncio.fixture
async def editor(context_initializer, task_mgr):
    """A real document editor with no window."""
    editor = DocEditor(task_manager=task_mgr, context=context_initializer)
    yield editor
    editor.cleanup()


@pytest_asyncio.fixture
async def api_context(editor):
    """An API context that runs main-thread work inline."""
    yield ApiContext(
        {
            "editor": editor,
            "run_on_main": lambda func, *args: func(*args),
            "snapshot": lambda: b"png",
        }
    )
