"""Tests for the depth map service."""

from __future__ import annotations

import pytest
from raycloud.provider import CloudProvider, CloudResponse
from raycloud.services.base import CloudService
from raycloud.services.depthmap.service import (
    DEPTH_ENDPOINT,
    REQUEST_TIMEOUT_SECONDS,
    DepthMapService,
)
from raycloud.services.depthmap.settings import DepthMapSettings
from raycloud.settings import Settings


class _FakeProvider(CloudProvider):
    def __init__(self, response: CloudResponse, account: dict | None = None):
        super().__init__(Settings())
        self._response = response
        self._account = account or {}
        self.captured: dict = {}

    async def post_multipart(self, path, *, fields, files, timeout):
        self.captured["path"] = path
        self.captured["fields"] = fields
        self.captured["files"] = files
        self.captured["timeout"] = timeout
        return self._response

    async def account(self) -> dict:
        return self._account


@pytest.mark.asyncio
async def test_generate_builds_the_depth_request():
    provider = _FakeProvider(
        CloudResponse(
            status=200,
            headers={
                "X-Depth-Width": "640",
                "X-Depth-Height": "480",
                "X-Depth-Model": "depth-model",
                "X-Depth-Process-Res": "512",
                "X-Depth-Seconds": "1.25",
            },
            content=b"depth-png",
        )
    )
    service = DepthMapService(
        provider,
        DepthMapSettings(
            process_res=512,
            enhance=False,
            invert=True,
            clip_limit=3.5,
        ),
    )

    response = await service.generate(b"source-png")

    assert isinstance(service, CloudService)
    assert provider.captured["path"] == DEPTH_ENDPOINT
    assert provider.captured["timeout"] == REQUEST_TIMEOUT_SECONDS
    assert provider.captured["fields"] == {
        "process_res": 512,
        "enhance": "false",
        "invert": "true",
        "clip_limit": 3.5,
    }
    filename, content, content_type = provider.captured["files"]["image"]
    assert filename == "input.png"
    assert content == b"source-png"
    assert content_type == "image/png"
    assert response.png == b"depth-png"
    assert response.width == 640
    assert response.height == 480
    assert response.model == "depth-model"
    assert response.process_res == 512
    assert response.seconds == pytest.approx(1.25)


@pytest.mark.asyncio
async def test_missing_response_headers_become_zero():
    provider = _FakeProvider(
        CloudResponse(status=200, headers={}, content=b"depth-png")
    )
    service = DepthMapService(provider)

    response = await service.generate(b"source-png")

    assert response.width == 0
    assert response.height == 0
    assert response.process_res == 0
    assert response.seconds == 0.0


@pytest.mark.asyncio
async def test_usage_reads_the_structured_depth_quota():
    provider = _FakeProvider(
        CloudResponse(status=200, headers={}, content=b""),
        account={
            "key": {"plan": "free"},
            "tier": {"name": "pro"},
            "services": {
                "depth": {
                    "requests": {
                        "used": 2,
                        "limit": 5,
                        "resets_at": "2026-12-12T00:00:00+00:00",
                    },
                    "megapixels": {"used": 3.5, "limit": 40.0},
                }
            },
        },
    )
    service = DepthMapService(provider)

    usage = await service.usage()

    assert usage.plan == "pro"
    assert usage.requests_used == 2
    assert usage.requests_limit == 5
    assert usage.megapixels_used == pytest.approx(3.5)
    assert usage.megapixels_limit == pytest.approx(40.0)
    assert usage.resets_at == "2026-12-12T00:00:00+00:00"
