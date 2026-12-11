"""Tests for reading the text entries of a debug dump."""

import zipfile
from pathlib import Path

from rayforge.debug import DebugDumpManager


def test_read_archive_text_keeps_only_text_entries(tmp_path: Path):
    archive = tmp_path / "dump.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("system_info.txt", "version 1")
        zf.writestr("app_config.yaml", "key: value")
        zf.writestr("image.png", b"\x89PNG")

    dumped = DebugDumpManager.read_archive_text(archive, 10_000)

    assert "system_info.txt" in dumped
    assert "app_config.yaml" in dumped
    assert "image.png" not in dumped
