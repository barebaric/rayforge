from unittest.mock import MagicMock

import pytest
from raygeo.geo import Matrix

from rayforge.core.step import Step
from rayforge.core.step_operates_on import OperatesOnMixin, StepOperatesOn


class _OperatesOnStep(OperatesOnMixin, Step):
    """Minimal concrete step that uses the operates-on mixin."""


@pytest.fixture
def step():
    """Provides a basic step with the operates-on mixin."""
    return _OperatesOnStep(typelabel="TestType", name="Test Step")


def test_plain_step_has_no_operates_on():
    """Steps without the mixin do not carry a contour selection."""
    assert not hasattr(Step(typelabel="Plain"), "operates_on")


def test_operates_on_defaults_to_all(step):
    """New steps process every contour class."""
    assert step.operates_on is StepOperatesOn.ALL


def test_set_operates_on_fires_updated(step):
    """Changing the contour selection updates the step and notifies."""
    handler = MagicMock()
    step.updated.connect(handler)

    step.set_operates_on(StepOperatesOn.NESTED | StepOperatesOn.OPEN)

    assert step.operates_on == (StepOperatesOn.NESTED | StepOperatesOn.OPEN)
    handler.assert_called_once_with(step)


def test_operates_on_serialization_round_trip(step):
    """A non-default selection survives to_dict/from_dict."""
    step.set_operates_on(StepOperatesOn.OUTERMOST)

    data = step.to_dict()
    assert data["operates_on"] == int(StepOperatesOn.OUTERMOST)

    restored = _OperatesOnStep.from_dict(data)
    assert restored.operates_on == StepOperatesOn.OUTERMOST


def test_operates_on_default_is_not_serialized(step):
    """The default selection is omitted to keep old files unchanged."""
    assert "operates_on" not in step.to_dict()


def test_operates_on_missing_key_loads_as_all():
    """Old project files without operates_on load as ALL."""
    step_dict = {
        "uid": "step-no-operates-on",
        "type": "step",
        "typelabel": "OldType",
        "visible": True,
        "matrix": Matrix.identity().to_list(),
        "per_workpiece_transformers_dicts": [],
        "per_step_transformers_dicts": [],
        "children": [],
    }
    restored = _OperatesOnStep.from_dict(step_dict)
    assert restored.operates_on is StepOperatesOn.ALL


def test_operates_on_invalid_value_loads_as_all():
    """Unknown bits from newer versions fall back to ALL."""
    step_dict = {
        "uid": "step-bad-operates-on",
        "type": "step",
        "typelabel": "FutureType",
        "visible": True,
        "matrix": Matrix.identity().to_list(),
        "per_workpiece_transformers_dicts": [],
        "per_step_transformers_dicts": [],
        "children": [],
        "operates_on": 8,
    }
    restored = _OperatesOnStep.from_dict(step_dict)
    assert restored.operates_on is StepOperatesOn.ALL


def test_operates_on_recipe_value_is_plain_int(step):
    """Recipes store the flag mask as an int, not an IntFlag object."""
    step.set_operates_on(StepOperatesOn.NESTED)
    value = type(step).recipe_value("operates_on", step.operates_on)
    assert value == int(StepOperatesOn.NESTED)
    assert type(value) is int
