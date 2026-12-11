"""Shared client for the Rayforge Cloud services.

``aiohttp`` is used because it is already a Rayforge dependency and the
caller runs inside the TaskManager event loop. Errors are translated
into messages a user can act on: a wrong key, an exhausted daily quota,
and an unreachable server are very different problems and must not all
say "failed".
"""

from __future__ import annotations

import logging
from gettext import gettext as _
from typing import Any

import aiohttp

from .settings import Settings

logger = logging.getLogger(__name__)

USAGE_ENDPOINT = "/me"
LICENSE_ENDPOINT = "/license/v1"
KEYS_ENDPOINT = "/keys/v1"

#: Key, usage, and licence calls are small and should fail fast.
DEFAULT_TIMEOUT_SECONDS = 30


class CloudServiceError(Exception):
    """A failure whose message is suitable for showing to the user."""


def _error_message(status: int, body: Any) -> str:
    """Turns a service error into something the user can act on."""

    detail = ""
    if isinstance(body, dict):
        detail = str(body.get("message") or "")

    if status == 400:
        return detail or _("The server rejected the request.")
    if status == 401:
        return _(
            "The API key was rejected. Check it in the Rayforge Cloud "
            "settings."
        )
    if status == 403:
        return _("This API key is not allowed to use this service.")
    if status == 413:
        return _("The request is too large for the server.")
    if status == 429:
        return _("Daily limit reached. Try again tomorrow.")
    if status == 503:
        return _("The server is busy. Try again in a few seconds.")
    if status >= 500:
        return _("The cloud server had a problem: %s") % (
            detail or f"HTTP {status}"
        )
    return detail or _("Unexpected server response (HTTP %s).") % status


class CloudClient:
    """Talks to the shared Rayforge Cloud endpoints."""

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
        timeout = aiohttp.ClientTimeout(total=DEFAULT_TIMEOUT_SECONDS)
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
                    raise CloudServiceError(
                        _error_message(response.status, body)
                    )
        except aiohttp.ClientError as error:
            raise CloudServiceError(
                _("Could not reach the cloud server at %s.")
                % self._settings.server_url
            ) from error
        except TimeoutError as error:
            raise CloudServiceError(
                _("The cloud server took too long to respond.")
            ) from error

        key = str((body or {}).get("api_key") or "")
        if not key:
            raise CloudServiceError(_("The server did not return an API key."))
        return body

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
            raise CloudServiceError(_("No API key configured."))

        timeout = aiohttp.ClientTimeout(total=DEFAULT_TIMEOUT_SECONDS)
        try:
            async with (
                aiohttp.ClientSession(timeout=timeout) as session,
                session.get(
                    self._url(USAGE_ENDPOINT), headers=self._headers
                ) as response,
            ):
                if response.status != 200:
                    raise CloudServiceError(
                        _error_message(
                            response.status, await _read_body(response)
                        )
                    )
                data = await response.json(content_type=None)
        except aiohttp.ClientError as error:
            raise CloudServiceError(
                _("Could not reach the cloud server at %s.")
                % self._settings.server_url
            ) from error
        except TimeoutError as error:
            raise CloudServiceError(
                _("The cloud server took too long to respond.")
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
            raise CloudServiceError(_("No API key configured."))

        timeout = aiohttp.ClientTimeout(total=DEFAULT_TIMEOUT_SECONDS)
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
                    raise CloudServiceError(
                        _error_message(response.status, body)
                    )
        except aiohttp.ClientError as error:
            raise CloudServiceError(
                _("Could not reach the cloud server at %s.")
                % self._settings.server_url
            ) from error
        except TimeoutError as error:
            raise CloudServiceError(
                _("The cloud server took too long to respond.")
            ) from error

        return str((body or {}).get("tier") or "")

    async def release_license(self) -> None:
        """Drops the server-side grant for this key."""
        timeout = aiohttp.ClientTimeout(total=DEFAULT_TIMEOUT_SECONDS)
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.delete(self._url(LICENSE_ENDPOINT), headers=self._headers),
        ):
            pass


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
