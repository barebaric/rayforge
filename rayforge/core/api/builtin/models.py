"""Result types shared by more than one built-in v1 API."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StepInfo:
    """One workflow step and its settings."""

    uid: str
    type: str
    name: str
    enabled: bool
    visible: bool
    workflow_uid: str | None
    target_uids: tuple[str, ...]
    summary: str
    passes: int | None
    settings: dict[str, Any]


@dataclass(frozen=True)
class WorkflowInfo:
    """One workflow with its steps."""

    uid: str
    name: str
    type: str
    type_label: str
    enabled: bool
    setup_uid: str | None
    color: str | None
    target_uids: tuple[str, ...]
    steps: tuple[StepInfo, ...]
