"""Tests for the Streamable HTTP transport."""

from __future__ import annotations

import aiohttp
import pytest
from mcp_server.protocol import McpProtocol, Tool, ToolRegistry
from mcp_server.server import McpHttpServer


async def echo(arguments):
    return {"echo": arguments.get("value")}


def make_server() -> McpHttpServer:
    tool = Tool(
        name="echo",
        description="Echo a value",
        input_schema={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
        handler=echo,
    )
    protocol = McpProtocol(ToolRegistry([tool]), server_version="1.0.0")
    return McpHttpServer(protocol, port=0)


@pytest.mark.asyncio
async def test_initialize_issues_a_session_and_reports_capabilities():
    server = make_server()
    server.start()
    try:
        url = f"http://127.0.0.1:{server.port}/mcp"
        async with (
            aiohttp.ClientSession() as session,
            session.post(
                url,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-06-18"},
                },
            ) as response,
        ):
            assert response.status == 200
            assert response.headers.get("Mcp-Session-Id")
            payload = await response.json()
            assert payload["result"]["capabilities"]
    finally:
        server.stop()


@pytest.mark.asyncio
async def test_tools_call_over_http():
    server = make_server()
    server.start()
    try:
        url = f"http://127.0.0.1:{server.port}/mcp"
        async with (
            aiohttp.ClientSession() as session,
            session.post(
                url,
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "echo",
                        "arguments": {"value": "hello"},
                    },
                },
            ) as response,
        ):
            assert response.status == 200
            payload = await response.json()
            assert payload["result"]["isError"] is False
    finally:
        server.stop()


@pytest.mark.asyncio
async def test_notifications_are_accepted_without_a_body():
    server = make_server()
    server.start()
    try:
        url = f"http://127.0.0.1:{server.port}/mcp"
        async with (
            aiohttp.ClientSession() as session,
            session.post(
                url,
                json={
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized",
                    "params": {},
                },
            ) as response,
        ):
            assert response.status == 202
            assert await response.read() == b""
    finally:
        server.stop()


@pytest.mark.asyncio
async def test_batch_requests_return_a_list():
    server = make_server()
    server.start()
    try:
        url = f"http://127.0.0.1:{server.port}/mcp"
        async with (
            aiohttp.ClientSession() as session,
            session.post(
                url,
                json=[
                    {"jsonrpc": "2.0", "id": 3, "method": "ping"},
                    {"jsonrpc": "2.0", "id": 4, "method": "ping"},
                ],
            ) as response,
        ):
            assert response.status == 200
            payload = await response.json()
            assert [item["id"] for item in payload] == [3, 4]
    finally:
        server.stop()


@pytest.mark.asyncio
async def test_get_mcp_is_rejected():
    server = make_server()
    server.start()
    try:
        url = f"http://127.0.0.1:{server.port}/mcp"
        async with (
            aiohttp.ClientSession() as session,
            session.get(url) as response,
        ):
            assert response.status == 405
    finally:
        server.stop()


@pytest.mark.asyncio
async def test_invalid_json_is_a_parse_error():
    server = make_server()
    server.start()
    try:
        url = f"http://127.0.0.1:{server.port}/mcp"
        async with (
            aiohttp.ClientSession() as session,
            session.post(
                url,
                data="{not json",
                headers={"Content-Type": "application/json"},
            ) as response,
        ):
            assert response.status == 400
            payload = await response.json()
            assert payload["error"]["code"] == -32700
    finally:
        server.stop()


@pytest.mark.asyncio
async def test_health_endpoint():
    server = make_server()
    server.start()
    try:
        url = f"http://127.0.0.1:{server.port}/health"
        async with (
            aiohttp.ClientSession() as session,
            session.get(url) as response,
        ):
            assert response.status == 200
            payload = await response.json()
            assert payload["ok"] is True
    finally:
        server.stop()
