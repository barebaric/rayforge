"""A fake ForgeFIRM machine: HTTPS with a self-signed certificate, a scoped
token, and a job runner that plays a posted program a few lines per poll."""

from __future__ import annotations

import asyncio
import hashlib
import ssl
import subprocess
from pathlib import Path

from aiohttp import web

TOKEN = "fft_" + "ab" * 16


def make_cert(tmp: Path) -> tuple[Path, Path, str]:
    key, crt = tmp / "key.pem", tmp / "cert.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=forgefirm-test",
            "-keyout",
            str(key),
            "-out",
            str(crt),
        ],
        check=True,
        capture_output=True,
    )
    der = ssl.PEM_cert_to_DER_cert(crt.read_text())
    digest = hashlib.sha256(der).hexdigest().upper()
    return (
        crt,
        key,
        ":".join(digest[i : i + 2] for i in range(0, len(digest), 2)),
    )


class FakeMachine:
    def __init__(
        self, lines_per_poll: int = 2, fail_with: str | None = None
    ) -> None:
        self.lines_per_poll = lines_per_poll
        self.fail_with = fail_with
        self.program: list[str] = []
        self.acked = 0
        self.state = "idle"
        self.reason = ""
        self.form: dict[str, str] = {}
        self.jogs: list[dict[str, str]] = []
        self.aborted = False
        self.mpos = [10.0, 20.0, 3.0]
        self.job_errors = 0  # answer this many GET /job with HTTP 500
        self.close_events = (
            False  # end each /events stream cleanly after hello
        )
        self.events_opened = 0
        self.events_open = 0

    def _auth(self, request: web.Request) -> None:
        if request.headers.get("Authorization") != f"Bearer {TOKEN}":
            raise web.HTTPUnauthorized(text='{"error":"no such token"}')

    async def motion_state(self, request):
        self._auth(request)
        return web.json_response(
            {
                "state": "Run" if self.state == "running" else "Idle",
                "mpos": self.mpos,
            }
        )

    async def post_job(self, request):
        self._auth(request)
        reader = await request.multipart()
        async for part in reader:
            data = (await part.read()).decode()
            if part.name == "program":
                self.program = data.splitlines()
            else:
                self.form[part.name] = data
        self.acked, self.state, self.reason = 0, "running", ""
        return web.json_response(self._record())

    async def get_job(self, request):
        self._auth(request)
        if self.job_errors:
            self.job_errors -= 1
            raise web.HTTPInternalServerError(text='{"error":"busy"}')
        if self.state == "running":
            self.acked = min(
                self.acked + self.lines_per_poll, len(self.program)
            )
            if self.fail_with and self.acked >= len(self.program) // 2:
                self.state, self.reason = "failed", self.fail_with
            elif self.acked >= len(self.program):
                self.state = "done"
        return web.json_response(self._record())

    async def abort(self, request):
        self._auth(request)
        self.aborted = True
        self.state, self.reason = "failed", "aborted"
        return web.json_response(self._record())

    async def jog(self, request):
        self._auth(request)
        self.jogs.append(dict(await request.post()))
        return web.json_response({"ok": True})

    async def cancel(self, request):
        self._auth(request)
        return web.json_response({"ok": True})

    async def events(self, request):
        self._auth(request)
        resp = web.StreamResponse(
            headers={"Content-Type": "text/event-stream"}
        )
        await resp.prepare(request)
        self.events_opened += 1
        self.events_open += 1
        try:
            await resp.write(
                b'retry: 5000\nevent: hello\ndata: {"max_streams":3}\n\n'
            )
            await resp.write(
                b'id: 1\nevent: job.paused\ndata: {"reason":"lid"}\n\n'
            )
            if self.close_events:
                await resp.write_eof()
                return resp
            while True:
                await asyncio.sleep(0.2)
                await resp.write(b": keep-alive\n\n")
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            self.events_open -= 1
        return resp

    def _record(self):
        return {
            "state": self.state,
            "owner": "job:rayforge",
            "program": True,
            "lines": len(self.program),
            "sent": self.acked,
            "acked": self.acked,
            "elapsed_s": 1,
            "reason": self.reason,
        }

    def app(self) -> web.Application:
        app = web.Application()
        app.add_routes(
            [
                web.get("/motion/state", self.motion_state),
                web.post("/job", self.post_job),
                web.get("/job", self.get_job),
                web.post("/job/abort", self.abort),
                web.post("/motion/jog", self.jog),
                web.post("/motion/cancel", self.cancel),
                web.get("/events", self.events),
            ]
        )
        return app


async def serve(
    machine: FakeMachine, crt: Path, key: Path
) -> tuple[web.AppRunner, int]:
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(crt, key)
    runner = web.AppRunner(machine.app())
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0, ssl_context=ctx)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, port
