"""
tool_library addon: cutting-tool library for CNC machining.

Worker entry point. Publishes the :func:`get_tool_manager` accessor as
the ``"tool_manager"`` service, which other addons resolve via the
global service registry::

    from rayforge.core.service_registry import service_registry

    get_tool_manager = service_registry.get("tool_manager")
    if get_tool_manager is not None:
        tool = get_tool_manager().get(tool_uid)
"""

import logging

from rayforge import config
from rayforge.core.hooks import hookimpl
from rayforge.core.service_registry import ServiceRegistry

from .manager import ToolManager, migrate_legacy_tools

logger = logging.getLogger(__name__)

ADDON_NAME = "tool_library"

_manager: ToolManager | None = None


def get_tool_manager() -> ToolManager:
    """Return the process-wide :class:`ToolManager` singleton (lazy)."""
    global _manager
    if _manager is None:
        base_dir = config.get_addon_data_dir(ADDON_NAME) / "tools"
        migrate_legacy_tools(config.CONFIG_DIR / "tools", base_dir)
        _manager = ToolManager(base_dir)
    return _manager


@hookimpl
def register_services(service_registry: ServiceRegistry) -> None:
    service_registry.register(
        "tool_manager", get_tool_manager, addon_name=ADDON_NAME
    )
