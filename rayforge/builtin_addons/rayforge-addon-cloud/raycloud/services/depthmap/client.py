"""Client for the Rayforge Cloud depth map service.

The shared key, usage, and licence calls live in the addon's
``raycloud.client``; this module adds the one depth-specific request and
maps its failures to advice the user can act on.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from gettext import gettext as _
from typing import Any

import aiohttp

from ...client import (
    CloudClient,
    CloudServiceError,
    _error_message,
    _read_body,
)
from ...settings import Settings
from .settings import DepthMapSettings

logger = logging.getLogger(__name__)

#: A warm conversion takes about a second, but a cold start loads a
#: 1.4 GB model, and the card is shared with other work: a single forward
#: pass has been measured at 85 s under contention. The server's own
#: queue waits longer than this, so this is the outer bound.
REQUEST_TIMEOUT_SECONDS = 600

#: Capabilities are versioned independently on the server; see its
#: README. Bump only when this addon is ready for a new version.
DEPTH_ENDPOINT = "/depth/v1"


@dataclass
class DepthResponse:
    png: bytes
    width: int
    height: int
    model: str
    process_res: int
    seconds: float


def _depth_error_message(status: int, body: Any) -> str:
    """Turns a depth service error into something the user can act on."""

    detail = ""
    if isinstance(body, dict):
        detail = str(body.get("message") or "")

    if status == 400:
        return detail or _("The server rejected the image.")
    if status == 403:
        return _("This API key is not allowed to use depth maps.")
    if status == 413:
        return _("The image is too large for the server.")
    if status == 429:
        return _(
            "Daily limit reached. You have used today's depth conversions."
        )
    if status == 503:
        return _("The server is busy. Try again in a few seconds.")
    if status >= 500:
        return _("The depth service had a problem: %s") % (
            detail or f"HTTP {status}"
        )
    return _error_message(status, body)


class DepthClient(CloudClient):
    """Talks to the hosted depth map service."""

    def __init__(
        self,
        settings: Settings,
        depth_settings: DepthMapSettings | None = None,
    ):
        super().__init__(settings)
        self._depth_settings = depth_settings or DepthMapSettings()

    async def generate(
        self, image_png: bytes, *, process_res: int | None = None
    ) -> DepthResponse:
        """Sends an image and returns the depth PNG."""

        if not self._settings.api_key:
            raise CloudServiceError(_("No API key configured."))

        if process_res is None:
            process_res = self._depth_settings.process_res

        form = aiohttp.FormData()
        form.add_field(
            "image", image_png, filename="input.png", content_type="image/png"
        )
        form.add_field("process_res", str(process_res))
        form.add_field("enhance", str(self._depth_settings.enhance).lower())
        form.add_field("invert", str(self._depth_settings.invert).lower())
        form.add_field("clip_limit", str(self._depth_settings.clip_limit))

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
                    raise CloudServiceError(
                        _depth_error_message(response.status, body)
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
            raise CloudServiceError(
                _("Could not reach the cloud server at %s.")
                % self._settings.server_url
            ) from error
        except TimeoutError as error:
            raise CloudServiceError(
                _("The depth service took too long to respond.")
            ) from error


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
