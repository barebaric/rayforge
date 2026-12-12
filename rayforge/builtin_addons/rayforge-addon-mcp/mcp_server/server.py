"""Streamable HTTP transport for the MCP server.

The server runs on its own asyncio event loop in a background thread,
so it never blocks the GTK main loop. Tool handlers that touch the
document hop back to the main thread through the callback the addon
passes in.

This implements the Streamable HTTP transport without server-sent
events: a POST carries one JSON-RPC message (or a batch) and the reply
is JSON. ``GET /mcp`` is answered with 405, which the specification
explicitly allows for servers that do not offer a server-to-client
stream.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import uuid
from typing import Any

from aiohttp import web

from .protocol import (
    INVALID_REQUEST,
    PARSE_ERROR,
    McpError,
    McpProtocol,
)
from .settings import DEFAULT_HOST, DEFAULT_PORT

logger = logging.getLogger(__name__)

MCP_PATH = "/mcp"
HEALTH_PATH = "/health"
SESSION_HEADER = "Mcp-Session-Id"

START_TIMEOUT = 10.0
STOP_TIMEOUT = 5.0


class McpHttpServer:
    """Runs the MCP endpoint on a background thread."""

    def __init__(
        self,
        protocol: McpProtocol,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
    ):
        self._protocol = protocol
        self.host = host
        self.port = port
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._runner: web.AppRunner | None = None
        self._started = threading.Event()
        self._error: BaseException | None = None
        self._sessions: set[str] = set()

    def start(self) -> None:
        """Start listening. Raises OSError when the port is taken."""
        if self._thread is not None:
            return
        self._started.clear()
        self._error = None
        self._thread = threading.Thread(
            target=self._run,
            name="rayforge-mcp",
            daemon=True,
        )
        self._thread.start()
        if not self._started.wait(timeout=START_TIMEOUT):
            self._thread = None
            raise RuntimeError("The MCP server did not start in time")
        if self._error is not None:
            error = self._error
            self._thread = None
            raise error

    def stop(self) -> None:
        """Stop listening and join the server thread."""
        loop = self._loop
        if loop is None or loop.is_closed():
            self._thread = None
            return

        async def cleanup() -> None:
            if self._runner is not None:
                await self._runner.cleanup()

        try:
            future = asyncio.run_coroutine_threadsafe(cleanup(), loop)
            future.result(timeout=STOP_TIMEOUT)
        except Exception:  # noqa: BLE001 - a stuck request must not hang
            logger.warning("The MCP server did not shut down cleanly")
        loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=STOP_TIMEOUT)
        self._runner = None
        self._thread = None
        self._loop = None
        logger.info("MCP server stopped")

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._start_app())
        except BaseException as error:  # noqa: BLE001 - reported to start()
            self._error = error
            self._started.set()
            loop.close()
            return
        self._started.set()
        loop.run_forever()
        loop.close()

    async def _start_app(self) -> None:
        app = web.Application()
        app.router.add_post(MCP_PATH, self._handle_post)
        app.router.add_get(MCP_PATH, self._handle_get)
        app.router.add_delete(MCP_PATH, self._handle_delete)
        app.router.add_get(HEALTH_PATH, self._handle_health)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self.port)
        await site.start()
        self._runner = runner
        addresses = runner.addresses
        if addresses:
            self.port = addresses[0][1]
        logger.info(
            "MCP server listening on http://%s:%s%s",
            self.host,
            self.port,
            MCP_PATH,
        )

    async def _handle_post(self, request: web.Request) -> web.Response:
        if request.content_type != "application/json":
            return web.json_response(
                {"error": "Content-Type must be application/json"},
                status=415,
            )
        try:
            payload = await request.json()
        except (json.JSONDecodeError, ValueError):
            return web.json_response(
                self._error_body(
                    None,
                    McpError(PARSE_ERROR, "Invalid JSON"),
                ),
                status=400,
            )

        session_id = request.headers.get(SESSION_HEADER)
        headers: dict[str, str] = {}
        if self._is_initialize(payload):
            session_id = uuid.uuid4().hex
            self._sessions.add(session_id)
        if session_id:
            headers[SESSION_HEADER] = session_id

        response = await self._handle_payload(payload)
        if response is None:
            return web.Response(status=202, headers=headers)
        return web.json_response(response, headers=headers)

    async def _handle_payload(self, payload: Any) -> Any:
        if isinstance(payload, list):
            if not payload:
                return self._error_body(
                    None,
                    McpError(INVALID_REQUEST, "Empty batch"),
                )
            responses = []
            for message in payload:
                response = await self._protocol.handle(message)
                if response is not None:
                    responses.append(response)
            return responses or None
        return await self._protocol.handle(payload)

    @staticmethod
    def _is_initialize(payload: Any) -> bool:
        return (
            isinstance(payload, dict) and payload.get("method") == "initialize"
        )

    @staticmethod
    def _error_body(request_id: Any, error: McpError) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": error.to_dict(),
        }

    async def _handle_get(self, request: web.Request) -> web.Response:
        return web.Response(
            status=405,
            headers={"Allow": "POST, DELETE"},
            text="This server does not offer an event stream",
        )

    async def _handle_delete(self, request: web.Request) -> web.Response:
        session_id = request.headers.get(SESSION_HEADER)
        if session_id:
            self._sessions.discard(session_id)
        return web.Response(status=204)

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "service": "rayforge-mcp",
                "path": MCP_PATH,
            }
        )
