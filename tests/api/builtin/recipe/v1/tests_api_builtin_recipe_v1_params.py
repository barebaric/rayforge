"""Tests for the ``recipe`` v1 parameter objects."""

import pytest

from rayforge.core.api.builtin.recipe.v1.params import ApplyRecipeParams


def test_apply_params_require_both_uids():
    with pytest.raises(ValueError, match="step_uid"):
        ApplyRecipeParams(step_uid="", recipe_uid="r")
    with pytest.raises(ValueError, match="recipe_uid"):
        ApplyRecipeParams(step_uid="s", recipe_uid="")
