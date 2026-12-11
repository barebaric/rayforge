"""Transport and account for Rayforge Cloud services.

The provider owns the wire protocol: HTTP, authentication, timeouts, and
turning status codes into actionable errors. A service owns only its own
request fields and response interpretation; it never opens a session.

The account settings are shared by every service and live in the addon,
not in another provider.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterable, AsyncIterator, Mapping
from dataclasses import dataclass
from gettext import gettext as _
from typing import Any

import aiohttp

from .settings import (
    DEFAULT_LICENSE_PRODUCT_ID,
    Settings,
)

logger = logging.getLogger(__name__)

USAGE_ENDPOINT = "/me"
LICENSE_ENDPOINT = "/license/v1"
KEYS_ENDPOINT = "/keys/v1"

#: Key, usage, and licence calls are small and should fail fast.
DEFAULT_TIMEOUT_SECONDS = 30


class CloudServiceError(Exception):
    """A failure whose message is suitable for showing to the user."""


@dataclass(frozen=True)
class CloudResponse:
    """One successful response from the cloud server."""

    status: int
    headers: Mapping[str, str]
    content: bytes
    body: Any = None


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
    if status == 404:
        return _("The cloud service was not found. Update Rayforge Cloud.")
    if status == 413:
        return _("The request is too large for the server.")
    if status == 429:
        return detail or _("Limit reached. Try again later.")
    if status == 503:
        return _("The server is busy. Try again in a few seconds.")
    if status >= 500:
        return _("The cloud server had a problem: %s") % (
            detail or f"HTTP {status}"
        )
    return detail or _("Unexpected server response (HTTP %s).") % status


def _parse_stream_line(
    raw: bytes, event: str
) -> tuple[str, dict[str, Any] | None]:
    """Parses one server-sent event line."""
    line = raw.decode("utf-8", "replace").rstrip("\r\n")
    if not line or line.startswith(":"):
        return event, None
    field, separator, value = line.partition(":")
    if not separator:
        return event, None
    value = value.lstrip()
    if field == "event":
        return value, None
    if field != "data":
        return event, None
    try:
        data = json.loads(value)
    except json.JSONDecodeError as error:
        raise CloudServiceError(
            _("The server returned an invalid stream.")
        ) from error
    return "", {"event": event or "message", "data": data}


def _decode_body(content: bytes) -> Any:
    """Decodes a JSON response body."""
    if not content:
        return None
    try:
        return json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        logger.warning("Cloud response was not valid JSON")
        return None


class CloudProvider:
    """The Rayforge Cloud account and its HTTP transport."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._license_claimed = False
        self._active_stream: aiohttp.ClientResponse | None = None

    def _url(self, path: str) -> str:
        return self.settings.server_url.rstrip("/") + path

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.settings.api_key}"}

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        form: aiohttp.FormData | None = None,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        authenticated: bool = True,
    ) -> CloudResponse:
        """Performs one request and maps failures for the user."""
        kwargs: dict[str, Any] = {}
        if authenticated:
            kwargs["headers"] = self._headers
        if json_body is not None:
            kwargs["json"] = json_body
        if form is not None:
            kwargs["data"] = form

        timeout_obj = aiohttp.ClientTimeout(total=timeout)
        try:
            async with (
                aiohttp.ClientSession(timeout=timeout_obj) as session,
                session.request(method, self._url(path), **kwargs) as response,
            ):
                content = await response.read()
                body = _decode_body(content)
                if response.status != 200:
                    logger.warning(
                        "Cloud %s %s returned %s: %s",
                        method,
                        path,
                        response.status,
                        body,
                    )
                    raise CloudServiceError(
                        _error_message(response.status, body)
                    )
                return CloudResponse(
                    status=response.status,
                    headers=dict(response.headers),
                    content=content,
                    body=body,
                )
        except aiohttp.ClientError as error:
            logger.warning("Cloud service unreachable: %s", error)
            raise CloudServiceError(
                _("Could not reach the cloud server at %s.")
                % self.settings.server_url
            ) from error
        except TimeoutError as error:
            raise CloudServiceError(
                _("The cloud server took too long to respond.")
            ) from error

    async def get_json(
        self, path: str, *, timeout: int = DEFAULT_TIMEOUT_SECONDS
    ) -> Any:
        """Returns a JSON response body from a GET request."""
        response = await self._request("GET", path, timeout=timeout)
        return response.body

    async def post_json(
        self,
        path: str,
        payload: Any,
        *,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        authenticated: bool = True,
    ) -> Any:
        """Returns a JSON response body from a POST request."""
        response = await self._request(
            "POST",
            path,
            json_body=payload,
            timeout=timeout,
            authenticated=authenticated,
        )
        return response.body

    async def post_multipart(
        self,
        path: str,
        *,
        fields: Mapping[str, object],
        files: Mapping[str, tuple[str, bytes, str]],
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> CloudResponse:
        """Posts a multipart form, returning the full response."""
        form = aiohttp.FormData()
        for name, value in fields.items():
            form.add_field(name, str(value))
        for name, (filename, content, content_type) in files.items():
            form.add_field(
                name,
                content,
                filename=filename,
                content_type=content_type,
            )
        return await self._request("POST", path, form=form, timeout=timeout)

    def abort_stream(self) -> None:
        """Closes the active streaming response, releasing its connection."""
        response = self._active_stream
        if response is not None:
            response.close()

    async def post_stream(
        self,
        path: str,
        payload: Any,
        *,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> AsyncIterator[dict[str, Any]]:
        """Posts JSON and yields parsed server-sent events."""
        if not self.settings.api_key:
            raise CloudServiceError(_("No API key configured."))

        async for event in self._stream_events(path, payload, timeout):
            yield event

    async def _stream_events(
        self, path: str, payload: Any, timeout: int
    ) -> AsyncIterator[dict[str, Any]]:
        timeout_obj = aiohttp.ClientTimeout(total=timeout)
        try:
            async with (
                aiohttp.ClientSession(timeout=timeout_obj) as session,
                session.post(
                    self._url(path),
                    json=payload,
                    headers=self._headers,
                ) as response,
            ):
                self._active_stream = response
                await self._check_stream_response(response)
                async for event in self._parse_events(response.content):
                    yield event
        except aiohttp.ClientError as error:
            logger.warning("Cloud stream unreachable: %s", error)
            raise CloudServiceError(
                _("Could not reach the cloud server at %s.")
                % self.settings.server_url
            ) from error
        except TimeoutError as error:
            raise CloudServiceError(
                _("The cloud server took too long to respond.")
            ) from error
        finally:
            self._active_stream = None

    @staticmethod
    async def _check_stream_response(response: aiohttp.ClientResponse) -> None:
        if response.status == 200:
            return
        body = _decode_body(await response.read())
        raise CloudServiceError(_error_message(response.status, body))

    @staticmethod
    async def _parse_events(
        content: AsyncIterable[bytes],
    ) -> AsyncIterator[dict[str, Any]]:
        event = ""
        async for raw in content:
            event, parsed = _parse_stream_line(raw, event)
            if parsed is not None:
                yield parsed

    async def delete(self, path: str) -> None:
        """Performs an authenticated DELETE request."""
        await self._request("DELETE", path)

    async def request_key(self, label: str = "") -> dict:
        """Asks the server for a free API key.

        No API key is required for this call: the point is that a client
        without one can become usable without the user visiting a CLI.
        """
        data = await self.post_json(
            KEYS_ENDPOINT,
            {"label": label},
            authenticated=False,
        )
        key = str((data or {}).get("api_key") or "")
        if not key:
            raise CloudServiceError(_("The server did not return an API key."))
        return data

    async def account(self) -> dict:
        """Returns the server's raw account, tier, and usage report."""
        if not self.settings.api_key:
            raise CloudServiceError(_("No API key configured."))
        await self._ensure_license()
        data = await self.get_json(USAGE_ENDPOINT)
        return data or {}

    async def claim_license(self) -> str:
        """Trades the configured store licence for a server tier."""
        if not self.settings.api_key:
            raise CloudServiceError(_("No API key configured."))
        data = await self.post_json(
            LICENSE_ENDPOINT,
            {
                "product_id": self.settings.license_product_id
                or DEFAULT_LICENSE_PRODUCT_ID,
                "license_key": self.settings.license_key,
            },
        )
        return str((data or {}).get("tier") or "")

    async def release_license(self) -> None:
        """Drops the server-side grant for this key."""
        await self.delete(LICENSE_ENDPOINT)

    async def ensure_ready(self, label: str = "") -> bool:
        """Makes the account usable and claims a configured licence.

        Returns whether a new API key was issued. The caller persists
        the settings after a new key arrives.
        """
        issued = False
        if not self.settings.api_key:
            data = await self.request_key(label)
            self.settings.api_key = str(data["api_key"])
            issued = True
        await self._ensure_license()
        return issued

    async def _ensure_license(self) -> None:
        """Claims a configured licence once; never blocks free use."""
        if not self.settings.license_key or self._license_claimed:
            return
        self._license_claimed = True
        try:
            await self.claim_license()
        except CloudServiceError:
            logger.warning(
                "Could not claim the Rayforge Cloud licence",
                exc_info=True,
            )
