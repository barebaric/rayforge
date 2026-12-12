"""Tests for the ``step`` v1 parameter objects."""

import pytest

from rayforge.core.api.builtin.step.v1.params import (
    AddStepParams,
    DescribeStepParams,
    RemoveStepParams,
    SetStepParams,
)


def test_add_params_require_a_workflow_and_type():
    with pytest.raises(ValueError, match="workflow_uid"):
        AddStepParams(workflow_uid="", type="CommandStep")
    with pytest.raises(ValueError, match="type"):
        AddStepParams(workflow_uid="w", type="")


def test_add_params_reject_empty_targets():
    with pytest.raises(ValueError, match="target_uids"):
        AddStepParams(workflow_uid="w", type="CommandStep", target_uids=())


def test_describe_and_remove_params_require_a_step():
    with pytest.raises(ValueError, match="step_uid"):
        DescribeStepParams(step_uid="")
    with pytest.raises(ValueError, match="step_uid"):
        RemoveStepParams(step_uid="")


def test_set_params_require_a_step():
    with pytest.raises(ValueError, match="step_uid"):
        SetStepParams(step_uid="")


def test_set_params_reject_empty_targets():
    with pytest.raises(ValueError, match="target_uids"):
        SetStepParams(step_uid="s", target_uids=())


def test_set_params_require_positive_passes():
    with pytest.raises(ValueError, match="passes"):
        SetStepParams(step_uid="s", passes=0)
