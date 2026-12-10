"""Tests for the MCP JSON-RPC layer."""

from __future__ import annotations

import json

import pytest
from mcp_server.protocol import (
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    McpError,
    McpProtocol,
    Tool,
    ToolRegistry,
    validate_arguments,
)


async def echo(arguments):
    return {"echo": arguments.get("value")}


def make_protocol() -> McpProtocol:
    tool = Tool(
        name="echo",
        title="Echo",
        description="Echo a value",
        input_schema={
            "type": "object",
            "properties": {
                "value": {"type": "string"},
                "count": {"type": "integer"},
                "mode": {"type": "string", "enum": ["a", "b"]},
            },
            "required": ["value"],
        },
        handler=echo,
        read_only=True,
        idempotent=True,
    )
    return McpProtocol(ToolRegistry([tool]), server_version="1.2.3")


@pytest.mark.asyncio
async def test_initialize_returns_capabilities():
    response = await make_protocol().handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"},
        }
    )

    assert response is not None
    result = response["result"]
    assert result["protocolVersion"] == "2025-03-26"
    assert result["capabilities"]["tools"] == {"listChanged": False}
    assert result["serverInfo"] == {
        "name": "rayforge",
        "version": "1.2.3",
    }
    assert result["instructions"]


@pytest.mark.asyncio
async def test_unknown_protocol_version_falls_back_to_the_newest():
    response = await make_protocol().handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "1999-01-01"},
        }
    )

    assert response is not None
    assert response["result"]["protocolVersion"] == "2025-06-18"


@pytest.mark.asyncio
async def test_tools_list_includes_schema_and_annotations():
    response = await make_protocol().handle(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
    )

    assert response is not None
    tools = response["result"]["tools"]
    assert len(tools) == 1
    tool = tools[0]
    assert tool["name"] == "echo"
    assert tool["title"] == "Echo"
    assert tool["inputSchema"]["required"] == ["value"]
    assert tool["annotations"]["readOnlyHint"] is True
    assert tool["annotations"]["openWorldHint"] is False


@pytest.mark.asyncio
async def test_tools_call_returns_json_text():
    response = await make_protocol().handle(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "echo", "arguments": {"value": "hello"}},
        }
    )

    assert response is not None
    result = response["result"]
    assert result["isError"] is False
    assert json.loads(result["content"][0]["text"]) == {"echo": "hello"}


@pytest.mark.asyncio
async def test_tools_call_rejects_unknown_tools():
    response = await make_protocol().handle(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "missing", "arguments": {}},
        }
    )

    assert response is not None
    assert response["error"]["code"] == INVALID_PARAMS
    assert "missing" in response["error"]["message"]


@pytest.mark.asyncio
async def test_tools_call_reports_handler_failures_as_tool_errors():
    async def failing(arguments):
        raise ValueError("no such item")

    tool = Tool(
        name="failing",
        description="Always fails",
        input_schema={"type": "object", "properties": {}},
        handler=failing,
    )
    protocol = McpProtocol(ToolRegistry([tool]))

    response = await protocol.handle(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "failing", "arguments": {}},
        }
    )

    assert response is not None
    result = response["result"]
    assert result["isError"] is True
    assert "no such item" in result["content"][0]["text"]


def echo_schema() -> dict:
    tool = make_protocol()._tools.get("echo")
    assert tool is not None
    return tool.input_schema


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"value": 1},
        {"value": "x", "count": True},
        {"value": "x", "mode": "c"},
        {"value": "x", "count": 1.5},
    ],
)
def test_argument_validation(arguments):
    schema = echo_schema()

    with pytest.raises(McpError):
        validate_arguments(schema, arguments)


def test_argument_validation_accepts_valid_input():
    schema = echo_schema()
    validate_arguments(schema, {"value": "x", "count": 2, "mode": "a"})


@pytest.mark.asyncio
async def test_notifications_get_no_response():
    response = await make_protocol().handle(
        {
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {},
        }
    )

    assert response is None


@pytest.mark.asyncio
async def test_unknown_method_is_an_error():
    response = await make_protocol().handle(
        {"jsonrpc": "2.0", "id": 6, "method": "unknown/method"}
    )

    assert response is not None
    assert response["error"]["code"] == METHOD_NOT_FOUND


@pytest.mark.asyncio
async def test_ping_returns_an_empty_result():
    response = await make_protocol().handle(
        {"jsonrpc": "2.0", "id": 7, "method": "ping"}
    )

    assert response is not None
    assert response["result"] == {}


@pytest.mark.asyncio
async def test_unadvertised_list_methods_return_empty_lists():
    protocol = make_protocol()

    for method, key in (
        ("resources/list", "resources"),
        ("resources/templates/list", "resourceTemplates"),
        ("prompts/list", "prompts"),
    ):
        response = await protocol.handle(
            {"jsonrpc": "2.0", "id": 8, "method": method}
        )
        assert response is not None
        assert response["result"] == {key: []}
