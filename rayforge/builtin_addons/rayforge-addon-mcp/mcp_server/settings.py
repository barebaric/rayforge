"""Settings of the built-in MCP server addon.

The addon manager owns how and where the values are persisted; this
module owns their meaning: the defaults, the environment overrides and
the validation of stored values.
"""

from __future__ import annotations

import ipaddress
import logging
import os
from dataclasses import asdict, dataclass

from rayforge.core.addon_settings import AddonSettings

logger = logging.getLogger(__name__)

ADDON_NAME = "mcp"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 9877

HOST_ENV = "RAYFORGE_MCP_HOST"
PORT_ENV = "RAYFORGE_MCP_PORT"

DEFAULTS = {
    "bind_address": DEFAULT_HOST,
    "port": DEFAULT_PORT,
}


def is_local_address(host: str) -> bool:
    """Whether a bind address only accepts connections from this machine."""
    host = host.strip().lower()
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _valid_port(value: object) -> int | None:
    """The value as a TCP port, or None when it is not one."""
    try:
        port = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if 1 <= port <= 65535:
        return port
    return None


def _valid_host(value: object) -> str:
    """The value as a stripped bind address, or "" when unusable."""
    if not isinstance(value, str):
        return ""
    return value.strip()


@dataclass
class Settings:
    """Where the MCP endpoint listens."""

    bind_address: str = DEFAULT_HOST
    port: int = DEFAULT_PORT

    @property
    def url(self) -> str:
        """The endpoint an MCP client connects to."""
        host = self.bind_address
        if host in ("0.0.0.0", "::"):
            host = "127.0.0.1"
        elif ":" in host:
            host = f"[{host}]"
        return f"http://{host}:{self.port}/mcp"

    @classmethod
    def from_dict(cls, data: dict) -> Settings:
        host = _valid_host(data.get("bind_address"))
        if not host:
            logger.warning(
                "Ignoring invalid bind address %r", data.get("bind_address")
            )
            host = DEFAULT_HOST

        port = _valid_port(data.get("port"))
        if port is None:
            logger.warning("Ignoring invalid port %r", data.get("port"))
            port = DEFAULT_PORT

        return cls(bind_address=host, port=port)

    def to_dict(self) -> dict:
        return asdict(self)


def load_settings() -> Settings:
    """Read the saved settings, with the environment taking precedence."""
    store = AddonSettings(ADDON_NAME, DEFAULTS)
    settings = Settings.from_dict(store.as_dict())

    host = _valid_host(os.environ.get(HOST_ENV))
    if host:
        settings.bind_address = host

    raw_port = os.environ.get(PORT_ENV)
    if raw_port:
        port = _valid_port(raw_port)
        if port is None:
            logger.warning("Ignoring invalid %s value %r", PORT_ENV, raw_port)
        else:
            settings.port = port
    return settings


def save_settings(settings: Settings) -> None:
    """Persist the settings through the addon manager's settings store."""
    AddonSettings(ADDON_NAME, DEFAULTS).update(settings.to_dict())
