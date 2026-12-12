"""Tests for the ``workflow`` v1 parameter objects."""

import pytest

from rayforge.core.api.builtin.workflow.v1.params import SetWorkflowParams


def test_set_params_require_a_workflow_uid():
    with pytest.raises(ValueError, match="workflow_uid"):
        SetWorkflowParams(workflow_uid="")
