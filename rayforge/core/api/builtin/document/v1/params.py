"""Parameters for the ``document`` v1 API."""

from dataclasses import dataclass
from typing import Literal

ImportMode = Literal["auto", "vector", "trace"]


def _check_size(name: str, value: float | None) -> None:
    if value is not None and value <= 0:
        raise ValueError(f"{name} must be greater than zero")


@dataclass(frozen=True)
class ImportFileParams:
    """Import a file as parts in the document."""

    path: str
    mode: ImportMode = "auto"
    workflow_uid: str | None = None
    x: float | None = None
    y: float | None = None
    width: float | None = None
    height: float | None = None

    def __post_init__(self) -> None:
        if not self.path:
            raise ValueError("path is required")
        if self.mode not in ("auto", "vector", "trace"):
            raise ValueError("mode must be auto, vector, or trace")
        _check_size("width", self.width)
        _check_size("height", self.height)


@dataclass(frozen=True)
class TransformItemsParams:
    """Move, resize, or rotate parts or groups."""

    uids: tuple[str, ...]
    x: float | None = None
    y: float | None = None
    width: float | None = None
    height: float | None = None
    angle: float | None = None
    keep_ratio: bool = True

    def __post_init__(self) -> None:
        if not self.uids:
            raise ValueError("uids must not be empty")
        if all(
            value is None
            for value in (self.x, self.y, self.width, self.height, self.angle)
        ):
            raise ValueError(
                "Nothing to change; give a position, size or angle"
            )
        _check_size("width", self.width)
        _check_size("height", self.height)


@dataclass(frozen=True)
class DeleteItemsParams:
    """Delete parts or groups."""

    uids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.uids:
            raise ValueError("uids must not be empty")
