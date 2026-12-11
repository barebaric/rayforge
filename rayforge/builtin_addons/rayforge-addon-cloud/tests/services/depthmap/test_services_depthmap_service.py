"""Tests for the depth map service entry point."""

from __future__ import annotations

import pytest
import raycloud.services.depthmap.service as service_module
from raycloud.services.depthmap.client import DepthResponse
from raycloud.services.depthmap.service import DepthMapService
from raycloud.services.depthmap.settings import DepthMapSettings
from raycloud.settings import Settings


@pytest.mark.asyncio
async def test_generate_delegates_to_the_client(monkeypatch):
    captured = {}

    class _FakeClient:
        def __init__(self, settings, depth_settings):
            captured["settings"] = settings
            captured["depth_settings"] = depth_settings

        async def generate(self, image):
            captured["image"] = image
            return DepthResponse(
                png=b"result",
                width=1,
                height=1,
                model="m",
                process_res=1024,
                seconds=0.0,
            )

    monkeypatch.setattr(service_module, "DepthClient", _FakeClient)
    settings = Settings(api_key="k")
    depth_settings = DepthMapSettings(process_res=512)
    service = DepthMapService(settings, depth_settings)

    response = await service.generate(b"source")

    assert response.png == b"result"
    assert captured["image"] == b"source"
    assert captured["settings"] is settings
    assert captured["depth_settings"] is depth_settings
