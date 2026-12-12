"""Tests for the Rayforge Cloud transport provider.

The provider owns the account and the wire protocol; these cover key
issuance, licence claiming, account reporting, and the generic requests
the services rely on.
"""

from __future__ import annotations

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from raycloud.provider import (
    NDJSON_MEDIA_TYPE,
    CloudProvider,
    CloudServiceError,
)
from raycloud.settings import Settings


def _provider(api_key: str = "", license_key: str = "") -> CloudProvider:
    return CloudProvider(Settings(api_key=api_key, license_key=license_key))


class TestEnsureReady:
    @pytest.mark.asyncio
    async def test_a_missing_key_is_issued(self, monkeypatch):
        provider = _provider()
        calls = []

        async def request_key(label=""):
            calls.append(label)
            return {"api_key": "issued"}

        monkeypatch.setattr(provider, "request_key", request_key)
        issued = await provider.ensure_ready(label="Depth Map")

        assert issued is True
        assert calls == ["Depth Map"]
        assert provider.settings.api_key == "issued"

    @pytest.mark.asyncio
    async def test_an_existing_key_is_kept(self, monkeypatch):
        provider = _provider(api_key="existing")

        async def request_key(label=""):
            raise AssertionError("the key must not be reissued")

        monkeypatch.setattr(provider, "request_key", request_key)
        issued = await provider.ensure_ready()

        assert issued is False
        assert provider.settings.api_key == "existing"

    @pytest.mark.asyncio
    async def test_a_configured_licence_is_claimed_once(self, monkeypatch):
        provider = _provider(api_key="k", license_key="licence-key")
        calls = []

        async def claim():
            calls.append(1)
            return "supporter"

        monkeypatch.setattr(provider, "claim_license", claim)
        await provider.ensure_ready()
        await provider.ensure_ready()

        assert calls == [1]


class TestAccount:
    @pytest.mark.asyncio
    async def test_account_returns_the_server_report(self, monkeypatch):
        provider = _provider(api_key="k")
        report = {
            "key": {"plan": "free"},
            "tier": {"name": "supporter"},
            "services": {"depth": {"requests": {"used": 2, "limit": 5}}},
        }

        async def get_json(path, *, timeout=30):
            assert path == "/me"
            return report

        monkeypatch.setattr(provider, "get_json", get_json)
        assert await provider.account() == report

    @pytest.mark.asyncio
    async def test_account_without_a_key_fails(self):
        provider = _provider()
        with pytest.raises(CloudServiceError, match="No API key"):
            await provider.account()


class TestClaimLicense:
    @pytest.mark.asyncio
    async def test_claim_without_a_key_fails(self):
        provider = _provider(license_key="licence-key")
        with pytest.raises(CloudServiceError, match="No API key"):
            await provider.claim_license()

    @pytest.mark.asyncio
    async def test_claim_posts_the_product_and_key(self, monkeypatch):
        provider = _provider(api_key="k", license_key="licence-key")
        captured = {}

        async def post_json(path, payload, *, timeout=30, authenticated=True):
            captured["path"] = path
            captured["payload"] = payload
            return {"tier": "supporter"}

        monkeypatch.setattr(provider, "post_json", post_json)
        assert await provider.claim_license() == "supporter"
        assert captured["path"] == "/license/v1"
        assert captured["payload"]["license_key"] == "licence-key"


class TestRequestKey:
    @pytest.mark.asyncio
    async def test_a_key_is_requested_without_authentication(
        self, monkeypatch
    ):
        provider = _provider()
        captured = {}

        async def post_json(path, payload, *, timeout=30, authenticated=True):
            captured["path"] = path
            captured["payload"] = payload
            captured["authenticated"] = authenticated
            return {"api_key": "issued"}

        monkeypatch.setattr(provider, "post_json", post_json)
        data = await provider.request_key(label="Depth Map")

        assert data["api_key"] == "issued"
        assert captured["path"] == "/keys/v1"
        assert captured["payload"] == {"label": "Depth Map"}
        assert captured["authenticated"] is False

    @pytest.mark.asyncio
    async def test_a_missing_key_in_the_response_fails(self, monkeypatch):
        provider = _provider()

        async def post_json(path, payload, *, timeout=30, authenticated=True):
            return {}

        monkeypatch.setattr(provider, "post_json", post_json)
        with pytest.raises(CloudServiceError):
            await provider.request_key()


class TestStreamParsing:
    @pytest.mark.asyncio
    async def test_the_stream_asks_for_ndjson(self):
        received = {}

        async def handler(request):
            received["accept"] = request.headers.get("Accept", "")
            return web.Response(
                body=(
                    b'{"event": "delta", "data": {"text": "hi"}}\n'
                    b'{"event": "done", "data": {}}\n'
                ),
                content_type=NDJSON_MEDIA_TYPE,
            )

        app = web.Application()
        app.router.add_post("/stream", handler)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            provider = CloudProvider(
                Settings(
                    server_url=str(client.make_url("/")).rstrip("/"),
                    api_key="k",
                )
            )
            events = [
                event async for event in provider.post_stream("/stream", {})
            ]
        finally:
            await client.close()

        assert received["accept"] == NDJSON_MEDIA_TYPE
        assert events == [
            {"event": "delta", "data": {"text": "hi"}},
            {"event": "done", "data": {}},
        ]

    @pytest.mark.asyncio
    async def test_parse_events_reads_structured_json_lines(self):
        async def lines():
            yield b'{"event": "delta", "data": {"text": "hi"}}\n'
            yield b"\n"
            yield b'{"event": "done", "data": {}}\n'

        events = [
            event async for event in CloudProvider._parse_events(lines())
        ]
        assert events == [
            {"event": "delta", "data": {"text": "hi"}},
            {"event": "done", "data": {}},
        ]

    @pytest.mark.asyncio
    async def test_invalid_json_is_reported(self):
        async def lines():
            yield b"not json\n"

        with pytest.raises(CloudServiceError):
            async for _event in CloudProvider._parse_events(lines()):
                pass
