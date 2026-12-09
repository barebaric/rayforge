"""Client for the AI Cloud depth service.

``aiohttp`` is used because it is already a Rayforge dependency and the
caller runs inside the TaskManager event loop. Errors are translated
into messages a user can act on: a wrong key, an exhausted daily quota,
and an unreachable server are very different problems and must not all
say "failed".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from gettext import gettext as _
from typing import Any

import aiohttp

from .settings import Settings

logger = logging.getLogger(__name__)

#: A warm conversion takes about a second, but a cold start loads a
#: 1.4 GB model, and the card is shared with other work: a single forward
#: pass has been measured at 85 s under contention. The server's own
#: queue waits longer than this, so this is the outer bound.
REQUEST_TIMEOUT_SECONDS = 600

#: Capabilities are versioned independently on the server; see its
#: README. Bump only when this addon is ready for a new version.
DEPTH_ENDPOINT = "/depth/v1"
USAGE_ENDPOINT = "/me"
LICENSE_ENDPOINT = "/license/v1"
KEYS_ENDPOINT = "/keys/v1"


class DepthServiceError(Exception):
    """A failure whose message is suitable for showing to the user."""


@dataclass
class DepthResponse:
    png: bytes
    width: int
    height: int
    model: str
    process_res: int
    seconds: float


def _error_message(status: int, body: Any) -> str:
    """Turns a service error into something the user can act on."""

    detail = ""
    if isinstance(body, dict):
        detail = str(body.get("message") or "")

    if status == 400:
        return detail or _("The server rejected the image.")
    if status == 401:
        return _("The API key was rejected. Check it in the AI settings.")
    if status == 403:
        return _("This API key is not allowed to use depth maps.")
    if status == 413:
        return _("The image is too large for the server.")
    if status == 429:
        return _(
            "Daily limit reached. You can convert %(count)s images per "
            "day; try again tomorrow."
        ) % {"count": _("a limited number of")}
    if status == 503:
        return _("The server is busy. Try again in a few seconds.")
    if status >= 500:
        return _("The depth server had a problem: %s") % (
            detail or f"HTTP {status}"
        )
    return detail or _("Unexpected server response (HTTP %s).") % status


class DepthClient:
    """Talks to the hosted depth service."""

    def __init__(self, settings: Settings):
        self._settings = settings

    def _url(self, path: str) -> str:
        return self._settings.server_url.rstrip("/") + path

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._settings.api_key}"}

    async def request_key(self, label: str = "") -> dict:
        """Asks the server for a free API key.

        No API key is required for this call: the point is that a client
        without one can become usable without the user visiting a CLI.
        """
        timeout = aiohttp.ClientTimeout(total=30)
        try:
            async with (
                aiohttp.ClientSession(timeout=timeout) as session,
                session.post(
                    self._url(KEYS_ENDPOINT),
                    json={"label": label},
                ) as response,
            ):
                body = await _read_body(response)
                if response.status != 200:
                    raise DepthServiceError(
                        _error_message(response.status, body)
                    )
        except aiohttp.ClientError as error:
            raise DepthServiceError(
                _("Could not reach the depth server at %s.")
                % self._settings.server_url
            ) from error
        except TimeoutError as error:
            raise DepthServiceError(
                _("The depth server took too long to respond.")
            ) from error

        key = str((body or {}).get("api_key") or "")
        if not key:
            raise DepthServiceError(_("The server did not return an API key."))
        return body

    async def generate(
        self, image_png: bytes, *, process_res: int | None = None
    ) -> DepthResponse:
        """Sends an image and returns the depth PNG."""

        if not self._settings.api_key:
            raise DepthServiceError(_("No API key configured."))

        form = aiohttp.FormData()
        form.add_field(
            "image", image_png, filename="input.png", content_type="image/png"
        )
        form.add_field(
            "process_res", str(process_res or self._settings.process_res)
        )
        form.add_field("enhance", str(self._settings.enhance).lower())
        form.add_field("invert", str(self._settings.invert).lower())
        form.add_field("clip_limit", str(self._settings.clip_limit))

        timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)
        try:
            async with (
                aiohttp.ClientSession(timeout=timeout) as session,
                session.post(
                    self._url(DEPTH_ENDPOINT),
                    data=form,
                    headers=self._headers,
                ) as response,
            ):
                if response.status != 200:
                    body = await _read_body(response)
                    logger.warning(
                        "Depth service returned %s: %s",
                        response.status,
                        body,
                    )
                    raise DepthServiceError(
                        _error_message(response.status, body)
                    )
                return DepthResponse(
                    png=await response.read(),
                    width=_int_header(response, "X-Depth-Width"),
                    height=_int_header(response, "X-Depth-Height"),
                    model=response.headers.get("X-Depth-Model", ""),
                    process_res=_int_header(response, "X-Depth-Process-Res"),
                    seconds=_float_header(response, "X-Depth-Seconds"),
                )
        except aiohttp.ClientError as error:
            logger.warning("Depth service unreachable: %s", error)
            raise DepthServiceError(
                _("Could not reach the depth server at %s.")
                % self._settings.server_url
            ) from error
        except TimeoutError as error:
            raise DepthServiceError(
                _("The depth server took too long to respond.")
            ) from error

    async def check(self) -> str:
        """Verifies the key and returns a short status description."""
        plan, used, total = await self.usage()
        return _(
            "Connected. Plan: %(plan)s. Used %(used)s of %(total)s today."
        ) % {"plan": plan, "used": used, "total": total}

    async def usage(self) -> tuple[str, int, int]:
        """Verifies the key and returns (plan, used, total) for today.

        The server reports both the limit and today's count, so the
        caller can show what is left without knowing the plan rules.
        """

        if not self._settings.api_key:
            raise DepthServiceError(_("No API key configured."))

        timeout = aiohttp.ClientTimeout(total=30)
        try:
            async with (
                aiohttp.ClientSession(timeout=timeout) as session,
                session.get(
                    self._url(USAGE_ENDPOINT), headers=self._headers
                ) as response,
            ):
                if response.status != 200:
                    raise DepthServiceError(
                        _error_message(
                            response.status, await _read_body(response)
                        )
                    )
                data = await response.json(content_type=None)
        except aiohttp.ClientError as error:
            raise DepthServiceError(
                _("Could not reach the depth server at %s.")
                % self._settings.server_url
            ) from error
        except TimeoutError as error:
            raise DepthServiceError(
                _("The depth server took too long to respond.")
            ) from error

        plan = (data.get("key") or {}).get("plan", "unknown")
        tier = (data.get("tier") or {}).get("name") or ""
        limits = data.get("limits") or {}
        today = data.get("today") or {}
        return (
            str(tier or plan),
            int(today.get("requests", 0)),
            int(limits.get("daily_requests", 0)),
        )

    async def claim_license(self, product_id: str, license_key: str) -> str:
        """Trades a store licence for a server tier.

        The server verifies the key with the store and raises the key's
        limits, so this is the only way the addon's paid level can come
        into effect for server work. Returns the tier it reports.
        """

        if not self._settings.api_key:
            raise DepthServiceError(_("No API key configured."))

        timeout = aiohttp.ClientTimeout(total=30)
        payload = {"product_id": product_id, "license_key": license_key}
        try:
            async with (
                aiohttp.ClientSession(timeout=timeout) as session,
                session.post(
                    self._url(LICENSE_ENDPOINT),
                    json=payload,
                    headers=self._headers,
                ) as response,
            ):
                body = await _read_body(response)
                if response.status != 200:
                    raise DepthServiceError(
                        _error_message(response.status, body)
                    )
        except aiohttp.ClientError as error:
            raise DepthServiceError(
                _("Could not reach the depth server at %s.")
                % self._settings.server_url
            ) from error
        except TimeoutError as error:
            raise DepthServiceError(
                _("The depth server took too long to respond.")
            ) from error

        return str((body or {}).get("tier") or "")

    async def release_license(self) -> None:
        """Drops the server-side grant for this key."""
        timeout = aiohttp.ClientTimeout(total=30)
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.delete(self._url(LICENSE_ENDPOINT), headers=self._headers),
        ):
            pass


def _int_header(response: aiohttp.ClientResponse, name: str) -> int:
    try:
        return int(response.headers.get(name, 0))
    except (TypeError, ValueError):
        return 0


def _float_header(response: aiohttp.ClientResponse, name: str) -> float:
    try:
        return float(response.headers.get(name, 0))
    except (TypeError, ValueError):
        return 0.0


async def _read_body(response: aiohttp.ClientResponse) -> Any:
    """Reads a JSON error body, falling back to text.

    A server error response is exactly the case where the body may be
    anything — an HTML page from a proxy, a truncated transfer, an empty
    reply — so a narrow exception list would raise inside the error path
    and hide the status code the caller needs.
    """
    try:
        return await response.json(content_type=None)
    except (ValueError, aiohttp.ContentTypeError):
        try:
            return await response.text()
        except (UnicodeDecodeError, aiohttp.ClientError):
            return ""
