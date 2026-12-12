"""Tests for the ``project`` v1 parameter objects."""

import pytest

from rayforge.core.api.builtin.project.v1.params import SaveProjectParams


def test_save_params_require_a_path():
    with pytest.raises(ValueError, match="path"):
        SaveProjectParams(path="")
