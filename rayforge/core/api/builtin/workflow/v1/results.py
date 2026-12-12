"""Result values for the ``workflow`` v1 API."""

from dataclasses import dataclass

from ...models import StepInfo, WorkflowInfo

__all__ = [
    "StepInfo",
    "WorkflowInfo",
    "WorkflowTypeInfo",
]


@dataclass(frozen=True)
class WorkflowTypeInfo:
    """One run order a workflow can use."""

    type: str
    label: str
    description: str
    default: bool
