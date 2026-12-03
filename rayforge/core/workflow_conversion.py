"""Conversion between workflow structures.

Conversion never mutates the source workflow. It builds a new workflow
with cloned steps so the caller can replace the old object undoably.

The target structure decides how it adopts the source workflow's
targets and steps via :meth:`Workflow._adopt`; the source only supplies
its ordered targets and steps.
"""

from __future__ import annotations

import uuid
from copy import deepcopy

from .step import Step
from .workflow import Workflow
from .workflow_registry import workflow_registry


def _clone_step(step: Step, uid: str | None = None) -> Step:
    clone = Step.from_dict(deepcopy(step.to_dict()))
    if uid is not None:
        clone.uid = uid
    return clone


def _derived_step_uid(step_uid: str, target_uid: str) -> str:
    """A deterministic, unique UID for a step cloned onto a target."""
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"workflow-step:{step_uid}:{target_uid}",
        )
    )


def build_converted_workflow(workflow: Workflow, target_type: str) -> Workflow:
    """Builds a new workflow of *target_type* from *workflow*."""
    target_cls = workflow_registry.get(target_type)
    if target_cls is None:
        raise ValueError(f"Unsupported workflow type: {target_type}")
    return target_cls.from_workflow(workflow)
