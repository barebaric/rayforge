"""Result values for the ``canvas`` v1 API."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PreviewResult:
    """A rendered canvas image."""

    png: bytes
    settled: bool
