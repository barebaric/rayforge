"""Turns Rayforge's debug archive into text for a GitHub issue."""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

from rayforge.context import get_context

logger = logging.getLogger(__name__)

MAX_DUMP_CHARS = 45_000
_TEXT_SUFFIXES = {
    ".yaml",
    ".yml",
    ".json",
    ".txt",
    ".log",
    ".md",
    ".csv",
}


def collect_debug_dump_text(limit: int = MAX_DUMP_CHARS) -> str:
    """Creates a debug archive and returns its text files as one dump."""
    archive = get_context().debug_dump_manager.create_dump_archive()
    if archive is None:
        raise RuntimeError("Rayforge could not create a debug dump.")
    try:
        return _archive_text(Path(archive), limit)
    finally:
        try:
            Path(archive).unlink()
        except OSError:
            logger.debug("Could not remove %s", archive, exc_info=True)


def _archive_text(archive: Path, limit: int) -> str:
    parts: list[str] = []
    with zipfile.ZipFile(archive) as zf:
        for name in sorted(zf.namelist()):
            path = Path(name)
            if path.suffix.lower() not in _TEXT_SUFFIXES:
                continue
            try:
                text = zf.read(name).decode("utf-8", "replace")
            except (OSError, KeyError):
                continue
            parts.append(f"===== {name} =====\n{text.strip()}\n")
            if sum(len(part) for part in parts) >= limit:
                break
    dumped = "\n".join(parts)
    if len(dumped) > limit:
        dumped = dumped[:limit] + "\n\n[debug dump truncated]"
    return dumped or "The debug dump contained no text files."
