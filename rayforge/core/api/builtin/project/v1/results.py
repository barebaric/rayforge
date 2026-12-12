"""Result values for the ``project`` v1 API."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SaveResult:
    """The project file that was written."""

    path: Path
