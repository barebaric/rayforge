"""Parameters for the ``step`` v1 API."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AddStepParams:
    """Add an operation step to a workflow."""

    workflow_uid: str
    type: str
    name: str | None = None
    target_uids: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not self.workflow_uid:
            raise ValueError("workflow_uid is required")
        if not self.type:
            raise ValueError("type is required")
        if self.target_uids is not None and not self.target_uids:
            raise ValueError("target_uids must not be empty")


@dataclass(frozen=True)
class RemoveStepParams:
    """Remove one step from its workflow."""

    step_uid: str

    def __post_init__(self) -> None:
        if not self.step_uid:
            raise ValueError("step_uid is required")


@dataclass(frozen=True)
class DescribeStepParams:
    """Read one step's settings."""

    step_uid: str

    def __post_init__(self) -> None:
        if not self.step_uid:
            raise ValueError("step_uid is required")


@dataclass(frozen=True)
class SetStepParams:
    """Change one step's name, state, targets, or settings."""

    step_uid: str
    name: str | None = None
    enabled: bool | None = None
    visible: bool | None = None
    target_uids: tuple[str, ...] | None = None
    settings: Mapping[str, Any] | None = None
    passes: int | None = None

    def __post_init__(self) -> None:
        if not self.step_uid:
            raise ValueError("step_uid is required")
        if self.target_uids is not None and not self.target_uids:
            raise ValueError("target_uids must not be empty")
        if self.passes is not None and self.passes < 1:
            raise ValueError("passes must be at least 1")
