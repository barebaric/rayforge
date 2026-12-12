"""Tests for the shared cloud service base."""

from __future__ import annotations

import pytest
from raycloud.provider import CloudProvider
from raycloud.services.base import CloudService
from raycloud.settings import Settings


class _FakeProvider(CloudProvider):
    def __init__(self, account: dict):
        super().__init__(Settings())
        self._account = account

    async def account(self) -> dict:
        return self._account


class _DepthLikeService(CloudService):
    name = "depthmap"


@pytest.mark.asyncio
async def test_quota_parses_the_services_resource_map():
    provider = _FakeProvider(
        {
            "key": {"plan": "free"},
            "tier": {"name": "supporter"},
            "services": {
                "depthmap": {
                    "requests": {
                        "service": "depthmap",
                        "resource": "requests",
                        "used": 2,
                        "limit": 5,
                        "resets_at": "2026-12-12T00:00:00+00:00",
                        "retry_after": 3600,
                    },
                    "megapixels": {
                        "service": "depthmap",
                        "resource": "megapixels",
                        "used": 3.5,
                        "limit": 40.0,
                        "resets_at": "2026-12-12T00:00:00+00:00",
                        "retry_after": 3600,
                    },
                }
            },
        }
    )
    service = _DepthLikeService(provider)

    quota = await service.quota()

    requests = quota.resource("requests")
    megapixels = quota.resource("megapixels")
    assert quota.plan == "supporter"
    assert requests is not None
    assert megapixels is not None
    assert requests.used == 2
    assert requests.limit == 5
    assert megapixels.remaining == pytest.approx(36.5)
    assert quota.resource("unused") is None


@pytest.mark.asyncio
async def test_a_service_without_reported_resources_has_an_empty_map():
    provider = _FakeProvider({"key": {"plan": "free"}})
    service = _DepthLikeService(provider)

    quota = await service.quota()

    assert quota.plan == "free"
    assert quota.resources == {}
