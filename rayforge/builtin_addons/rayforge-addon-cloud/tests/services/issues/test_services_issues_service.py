"""Tests for the issue reporting service and debug dump."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from raycloud.provider import CloudProvider
from raycloud.services.issues.debug_dump import _archive_text
from raycloud.services.issues.service import (
    ISSUE_ENDPOINT,
    REQUEST_TIMEOUT_SECONDS,
    IssueService,
)
from raycloud.settings import Settings


class _FakeProvider(CloudProvider):
    def __init__(self, response: dict):
        super().__init__(Settings(api_key="k"))
        self._response = response
        self.captured: dict = {}

    async def post_json(
        self, path, payload, *, timeout=30, authenticated=True
    ):
        self.captured["path"] = path
        self.captured["payload"] = payload
        self.captured["timeout"] = timeout
        return self._response


@pytest.mark.asyncio
async def test_report_posts_version_and_debug_dump():
    provider = _FakeProvider({"id": 7, "url": "https://example.test/7"})
    service = IssueService(provider)

    result = await service.report(
        description="It stopped",
        version="1.2.3",
        debug_dump="logs",
        contact="me@example.test",
        notes="note",
    )

    assert result.number == 7
    assert result.url == "https://example.test/7"
    assert provider.captured["path"] == ISSUE_ENDPOINT
    assert provider.captured["payload"]["version"] == "1.2.3"
    assert provider.captured["payload"]["debug_dump"] == "logs"
    assert provider.captured["timeout"] == REQUEST_TIMEOUT_SECONDS


def test_the_debug_dump_keeps_only_text_entries(tmp_path: Path):
    archive = tmp_path / "dump.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("system_info.txt", "version 1")
        zf.writestr("app_config.yaml", "key: value")
        zf.writestr("image.png", b"\x89PNG")

    dumped = _archive_text(archive, 10_000)

    assert "system_info.txt" in dumped
    assert "app_config.yaml" in dumped
    assert "image.png" not in dumped
