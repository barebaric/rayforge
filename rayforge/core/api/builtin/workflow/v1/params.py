"""Parameters for the ``workflow`` v1 API."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AddWorkflowParams:
    """Add a workflow that runs with a setup."""

    name: str | None = None
    setup_uid: str | None = None
    workflow_type: str | None = None


@dataclass(frozen=True)
class SetWorkflowParams:
    """Rename, enable, color, or convert a workflow."""

    workflow_uid: str
    name: str | None = None
    enabled: bool | None = None
    color: str | None = None
    workflow_type: str | None = None

    def __post_init__(self) -> None:
        if not self.workflow_uid:
            raise ValueError("workflow_uid is required")
