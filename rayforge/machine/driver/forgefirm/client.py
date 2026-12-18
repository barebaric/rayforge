"""ForgeFIRM's HTTPS API, as a scoped token sees it.

Routes and the capability each needs (forgectrl main.c route table):
  GET  /status, /motion/state, /job   machine.read
  GET  /events                        events
  POST /job, /job/abort               motion.job
  POST /motion/jog, /motion/cancel    motion.jog

A scoped token is accepted over HTTPS only. The machine's certificate is
self-signed, so it is pinned by its SHA-256 fingerprint, the one GET
/settings reports as tls_fingerprint. A request that presents a scoped
token skips forgectrl's origin checks, so any name that resolves works.

Nothing here imports Rayforge.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import aiohttp


class ForgeFirmError(Exception):
    """The machine refused a request, or could not be reached."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def parse_fingerprint(text: str) -> bytes:
    """'C0:36:8B:...' (or plain hex) as the 32 bytes aiohttp pins."""
    hexdigits = "".join(c for c in text if c not in ": \t").lower()
    try:
        raw = bytes.fromhex(hexdigits)
    except ValueError as err:
        raise ForgeFirmError(f"'{text}' is not a SHA-256 fingerprint") from err
    if len(raw) != 32:
        raise ForgeFirmError(
            f"'{text}' is not a SHA-256 fingerprint (32 bytes)"
        )
    return raw


async def fetch_identity(host: str, timeout: float = 10.0) -> dict[str, Any]:
    """GET http://host/settings without a token.

    Returns machine_id, version, tls_fingerprint and the address used.

    This read is open to the LAN by default (panel_open_reads). forgectrl
    answers it only when Host is an address or the machine's bare name, so
    the name is resolved first and the address used.
    """
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, 80, type=0, proto=0)
    except OSError as err:
        raise ForgeFirmError(f"{host} could not be resolved: {err}") from err
    if not infos:
        raise ForgeFirmError(f"{host} could not be resolved")
    address = next(
        (i[4][0] for i in infos if ":" not in i[4][0]), infos[0][4][0]
    )
    url = f"http://{address}/settings"
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=timeout)
    ) as session:
        try:
            async with session.get(url) as resp:
                if resp.status != 200:
                    raise ForgeFirmError(
                        f"{url}: HTTP {resp.status}", resp.status
                    )
                doc = await resp.json(content_type=None)
        except (TimeoutError, aiohttp.ClientError) as err:
            raise ForgeFirmError(f"{host} did not answer: {err}") from err
    if not isinstance(doc, dict) or not doc.get("tls_fingerprint"):
        raise ForgeFirmError(
            f"{host} is not a ForgeFIRM machine (no tls_fingerprint in "
            "/settings)"
        )
    return {
        "machine_id": doc.get("machine_id"),
        "version": doc.get("version"),
        "tls_fingerprint": doc["tls_fingerprint"],
        "address": address,
    }


class ForgeFirmClient:
    def __init__(self, host: str, token: str, fingerprint: str) -> None:
        self.host = host
        self._token = token.strip()
        self._pin = aiohttp.Fingerprint(parse_fingerprint(fingerprint))
        self._session: aiohttp.ClientSession | None = None

    def _url(self, path: str) -> str:
        return f"https://{self.host}{path}"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"}

    def _sess(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(ssl=self._pin)
            )
        return self._session

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def _request(
        self, method: str, path: str, *, timeout: float = 15.0, **kw: Any
    ) -> Any:
        try:
            async with self._sess().request(
                method,
                self._url(path),
                headers=self._headers(),
                timeout=aiohttp.ClientTimeout(total=timeout),
                **kw,
            ) as resp:
                body = await resp.text()
                if resp.status != 200:
                    raise ForgeFirmError(
                        _refusal(path, resp.status, body), resp.status
                    )
                try:
                    return json.loads(body) if body.strip() else {}
                except ValueError:
                    return {"text": body}
        except aiohttp.ServerFingerprintMismatch as err:
            raise ForgeFirmError(
                f"{self.host}'s certificate does not match the pinned "
                "fingerprint: "
                "check the fingerprint in the machine settings"
            ) from err
        except (TimeoutError, aiohttp.ClientError, OSError) as err:
            raise ForgeFirmError(
                f"{self.host}{path}: {type(err).__name__}: {err}"
            ) from err

    async def motion_state(self) -> dict[str, Any]:
        return await self._request("GET", "/motion/state")

    async def job(self) -> dict[str, Any]:
        return await self._request("GET", "/job")

    async def post_job(
        self,
        name: str,
        program: str,
        unlock: bool = True,
        timeout_s: int | None = None,
    ) -> dict[str, Any]:
        form = aiohttp.FormData()
        form.add_field("name", name)
        if unlock:
            form.add_field("unlock", "1")
        if timeout_s:
            form.add_field("timeout_s", str(int(timeout_s)))
        form.add_field(
            "program",
            program.encode("ascii"),
            filename=f"{name}.gcode",
            content_type="text/plain",
        )
        return await self._request("POST", "/job", data=form, timeout=120.0)

    async def abort_job(self) -> dict[str, Any]:
        return await self._request("POST", "/job/abort")

    async def jog(
        self,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        feed: float | None = None,
    ) -> dict[str, Any]:
        data = {"x": f"{x:.4f}", "y": f"{y:.4f}", "z": f"{z:.4f}"}
        if feed:
            data["feed"] = f"{feed:.0f}"
        return await self._request("POST", "/motion/jog", data=data)

    async def cancel_jog(self) -> dict[str, Any]:
        return await self._request("POST", "/motion/cancel")

    async def events(self) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """The machine's server-sent events, as (name, data).

        The stream never ends on its own: when the machine closes it, this
        raises ForgeFirmError like any other loss of the connection.
        """
        timeout = aiohttp.ClientTimeout(
            total=None, sock_connect=10, sock_read=30
        )
        try:
            async with self._sess().get(
                self._url("/events"), headers=self._headers(), timeout=timeout
            ) as resp:
                if resp.status != 200:
                    raise ForgeFirmError(
                        _refusal("/events", resp.status, await resp.text()),
                        resp.status,
                    )
                name, data = None, []
                async for raw in resp.content:
                    line = raw.decode("utf-8", "replace").rstrip("\r\n")
                    if line.startswith(":"):
                        continue
                    if not line:
                        if name:
                            try:
                                doc = (
                                    json.loads("\n".join(data)) if data else {}
                                )
                            except ValueError:
                                doc = {}
                            yield name, doc if isinstance(doc, dict) else {}
                        name, data = None, []
                        continue
                    key, _, value = line.partition(":")
                    value = value.removeprefix(" ")
                    if key == "event":
                        name = value
                    elif key == "data":
                        data.append(value)
        except aiohttp.ServerFingerprintMismatch as err:
            raise ForgeFirmError(
                f"{self.host}'s certificate does not match the pinned "
                "fingerprint"
            ) from err
        except (TimeoutError, aiohttp.ClientError, OSError) as err:
            raise ForgeFirmError(
                f"{self.host}/events: {type(err).__name__}: {err}"
            ) from err
        raise ForgeFirmError(f"{self.host} closed the event stream")


def _refusal(path: str, status: int, body: str) -> str:
    try:
        words = json.loads(body).get("error") or body
    except (ValueError, AttributeError):
        words = body
    words = (words or "").strip()[:300]
    if status == 401:
        return f"{path}: the token was not accepted ({words or 'HTTP 401'})"
    if status == 403:
        return (
            f"{path}: refused ({words or 'HTTP 403'}): does the token "
            "have the capability this needs?"
        )
    return f"{path}: HTTP {status} {words}".strip()
