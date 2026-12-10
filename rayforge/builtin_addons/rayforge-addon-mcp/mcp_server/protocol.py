"""A dependency-free MCP (Model Context Protocol) implementation.

The addon offers tools to MCP clients over the Streamable HTTP
transport. This module implements the protocol layer — JSON-RPC
framing, version negotiation, tool schemas and dispatch — while
:mod:`mcp_server.server` handles the HTTP transport and
:mod:`mcp_server.tools` implements the individual tools.

Only the parts required to offer tools are implemented: the server
advertises the ``tools`` capability and nothing else.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

SERVER_NAME = "rayforge"

#: The newest protocol revision this server implements.
PROTOCOL_VERSION = "2025-06-18"

#: Revisions a client may request. The server answers with the
#: requested revision when it knows it, and with the newest one
#: otherwise, which is what the specification prescribes. Only the
#: Streamable HTTP revisions are listed: 2024-11-05 uses a different
#: transport, which this endpoint does not offer.
SUPPORTED_PROTOCOL_VERSIONS = (
    "2025-06-18",
    "2025-03-26",
)

INSTRUCTIONS = (
    "Rayforge is a laser cutting and engraving application. These tools "
    "edit the document that is open in the running Rayforge window. "
    "Positions are machine coordinates in millimeters, power is a "
    "fraction from 0.0 to 1.0, and speeds are millimeters per minute. "
    "Every change is undoable in Rayforge. The tools never move or start "
    "the machine; the user checks the result and starts the job."
)

# JSON-RPC error codes.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class McpError(Exception):
    """A JSON-RPC error that is reported back to the client."""

    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data

    def to_dict(self) -> dict[str, Any]:
        error: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
        }
        if self.data is not None:
            error["data"] = self.data
        return error


ToolHandler = Callable[[dict[str, Any]], Awaitable[Any]]


@dataclass(frozen=True)
class Tool:
    """One callable tool exposed to MCP clients."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolHandler
    title: str = ""
    read_only: bool = False
    destructive: bool = False
    idempotent: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize the tool for ``tools/list``."""
        result: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": {
                "readOnlyHint": self.read_only,
                "destructiveHint": self.destructive,
                "idempotentHint": self.idempotent,
                "openWorldHint": False,
            },
        }
        if self.title:
            result["title"] = self.title
        return result


class ToolRegistry:
    """The set of tools the server offers, keyed by name."""

    def __init__(self, tools: list[Tool]):
        self._tools = {tool.name: tool for tool in tools}

    def get(self, name: str) -> Tool | None:
        """Return the tool with the given name, or None."""
        return self._tools.get(name)

    def all(self) -> list[Tool]:
        """Return all tools in registration order."""
        return list(self._tools.values())


def _matches_type(value: Any, expected: str) -> bool:
    """Check a JSON value against a JSON Schema primitive type."""
    if expected == "string":
        return isinstance(value, str)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def _validate_value(value: Any, schema: dict[str, Any], path: str) -> None:
    """Validate one value against the subset of JSON Schema we use."""
    expected = schema.get("type")
    if isinstance(expected, list):
        if not any(_matches_type(value, item) for item in expected):
            raise McpError(
                INVALID_PARAMS,
                f"'{path}' must be one of {expected}",
            )
    elif isinstance(expected, str) and not _matches_type(value, expected):
        raise McpError(
            INVALID_PARAMS,
            f"'{path}' must be of type {expected}",
        )

    choices = schema.get("enum")
    if isinstance(choices, list) and value not in choices:
        raise McpError(
            INVALID_PARAMS,
            f"'{path}' must be one of {choices}",
        )

    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        item_schema = schema["items"]
        for index, item in enumerate(value):
            _validate_value(item, item_schema, f"{path}[{index}]")

    if isinstance(value, dict):
        _validate_object(value, schema, path, schema.get("properties", {}))


def _validate_object(
    arguments: dict[str, Any],
    schema: dict[str, Any],
    path: str,
    properties: dict[str, Any],
) -> None:
    """Validate the required keys and known values of an object."""
    for key in schema.get("required", []):
        if key not in arguments:
            raise McpError(
                INVALID_PARAMS,
                f"Missing required argument '{key}'",
            )
    for key, value in arguments.items():
        prop_schema = properties.get(key)
        if isinstance(prop_schema, dict):
            _validate_value(value, prop_schema, f"{path}.{key}")


def validate_arguments(
    schema: dict[str, Any], arguments: dict[str, Any]
) -> None:
    """Raise :class:`McpError` when arguments do not fit the schema."""
    if not isinstance(arguments, dict):
        raise McpError(INVALID_PARAMS, "Arguments must be an object")
    _validate_object(
        arguments, schema, "arguments", schema.get("properties", {})
    )


class McpProtocol:
    """Handles one MCP session's JSON-RPC messages."""

    def __init__(self, tools: ToolRegistry, server_version: str = ""):
        self._tools = tools
        self._server_version = server_version

    async def handle(self, message: Any) -> dict[str, Any] | None:
        """Handle one JSON-RPC message.

        Returns the response dictionary, or None for notifications and
        client responses, which get no reply.
        """
        if not isinstance(message, dict):
            return self._error_response(
                None,
                McpError(INVALID_REQUEST, "Invalid request"),
            )

        request_id = message.get("id")
        method = message.get("method")
        if method is None:
            logger.debug("Ignoring a JSON-RPC response from the client")
            return None
        if not isinstance(method, str):
            return self._error_response(
                request_id,
                McpError(INVALID_REQUEST, "Invalid request"),
            )

        is_notification = "id" not in message
        params = message.get("params") or {}
        if not isinstance(params, dict):
            if is_notification:
                return None
            return self._error_response(
                request_id,
                McpError(INVALID_PARAMS, "Params must be an object"),
            )

        try:
            result = await self._dispatch(method, params)
        except McpError as error:
            if is_notification:
                return None
            return self._error_response(request_id, error)
        except Exception as error:
            logger.exception("Unhandled MCP request failure")
            if is_notification:
                return None
            return self._error_response(
                request_id,
                McpError(INTERNAL_ERROR, f"{type(error).__name__}: {error}"),
            )

        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    @staticmethod
    def _error_response(request_id: Any, error: McpError) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": error.to_dict(),
        }

    async def _dispatch(self, method: str, params: dict[str, Any]) -> Any:
        if method == "initialize":
            return self._initialize(params)
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [tool.to_dict() for tool in self._tools.all()]}
        if method == "tools/call":
            return await self._call_tool(params)
        if method == "resources/list":
            return {"resources": []}
        if method == "resources/templates/list":
            return {"resourceTemplates": []}
        if method == "prompts/list":
            return {"prompts": []}
        if method == "logging/setLevel":
            return {}
        if method.startswith("notifications/"):
            return None
        raise McpError(METHOD_NOT_FOUND, f"Unknown method '{method}'")

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        requested = params.get("protocolVersion")
        if requested in SUPPORTED_PROTOCOL_VERSIONS:
            version = requested
        else:
            version = PROTOCOL_VERSION
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {
                "name": SERVER_NAME,
                "version": self._server_version,
            },
            "instructions": INSTRUCTIONS,
        }

    async def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise McpError(INVALID_PARAMS, "Missing tool name")

        tool = self._tools.get(name)
        if tool is None:
            raise McpError(INVALID_PARAMS, f"Unknown tool '{name}'")

        arguments = params.get("arguments") or {}
        validate_arguments(tool.input_schema, arguments)

        try:
            result = await tool.handler(arguments)
        except Exception as error:
            logger.warning(
                "MCP tool '%s' failed: %s", name, error, exc_info=True
            )
            return {
                "content": [
                    {
                        "type": "text",
                        "text": f"{type(error).__name__}: {error}",
                    }
                ],
                "isError": True,
            }

        text = json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        return {
            "content": [{"type": "text", "text": text}],
            "isError": False,
        }
