"""Parameters for the ``project`` v1 API."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SaveProjectParams:
    """Save the document as a project file."""

    path: str

    def __post_init__(self) -> None:
        if not self.path:
            raise ValueError("path is required")
