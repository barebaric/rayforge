"""Tests for the Rayforge Cloud transport provider.

The provider owns the account and the wire protocol; these cover key
issuance, licence claiming, account reporting, and the generic requests
the services rely on.
"""

from __future__ import annotations

import pytest
from raycloud.provider import CloudProvider, CloudServiceError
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
            return "pro"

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
            "tier": {"name": "pro"},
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
            return {"tier": "pro"}

        monkeypatch.setattr(provider, "post_json", post_json)
        assert await provider.claim_license() == "pro"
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
    def test_event_line_names_the_next_payload(self):
        from raycloud.provider import _parse_stream_line

        event, parsed = _parse_stream_line(b"event: delta\n", "")
        assert event == "delta"
        assert parsed is None

        event, parsed = _parse_stream_line(b'data: {"text": "hi"}\n', event)
        assert event == ""
        assert parsed == {"event": "delta", "data": {"text": "hi"}}

    def test_payload_without_event_is_a_message(self):
        from raycloud.provider import _parse_stream_line

        _event, parsed = _parse_stream_line(b"data: {}\n", "")
        assert parsed == {"event": "message", "data": {}}

    def test_invalid_json_is_reported(self):
        from raycloud.provider import _parse_stream_line

        with pytest.raises(CloudServiceError):
            _parse_stream_line(b"data: nope\n", "")

    @pytest.mark.asyncio
    async def test_parse_events_reads_a_line_stream(self):
        from raycloud.provider import CloudProvider

        async def lines():
            yield b": keepalive\n"
            yield b"event: delta\n"
            yield b'data: {"text": "hi"}\n'
            yield b"\n"

        events = [
            event async for event in CloudProvider._parse_events(lines())
        ]
        assert events == [{"event": "delta", "data": {"text": "hi"}}]
