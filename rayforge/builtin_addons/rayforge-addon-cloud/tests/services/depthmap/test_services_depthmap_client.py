"""Tests for the depth map client."""

from __future__ import annotations

import pytest
from raycloud.client import CloudServiceError
from raycloud.services.depthmap.client import (
    DepthClient,
    _depth_error_message,
)
from raycloud.services.depthmap.settings import DepthMapSettings
from raycloud.settings import Settings


def test_forbidden_names_the_depth_service():
    assert "depth" in _depth_error_message(403, {})


def test_a_large_image_gets_an_actionable_message():
    assert "too large" in _depth_error_message(413, {})


def test_an_exhausted_quota_names_the_limit():
    assert "Daily limit" in _depth_error_message(429, {})


def test_a_server_error_includes_the_detail():
    message = _depth_error_message(500, {"message": "CUDA out of memory"})
    assert "CUDA out of memory" in message


@pytest.mark.asyncio
async def test_generate_without_a_key_fails_before_any_request():
    client = DepthClient(Settings(api_key=""), DepthMapSettings())
    with pytest.raises(CloudServiceError, match="No API key"):
        await client.generate(b"png")
