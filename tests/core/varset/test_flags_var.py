import pytest

from rayforge.core.varset import FlagsVar
from rayforge.core.varset.var import ValidationError


def _var(**kwargs):
    return FlagsVar(
        key="operates_on",
        label="Operates on",
        choices=[("Outer", 1), ("Inner", 2), ("Open", 4)],
        **kwargs,
    )


def test_default_value():
    assert _var(default=7).value == 7


def test_accepts_known_combinations():
    var = _var(default=7)
    var.value = 3
    assert var.value == 3


def test_rejects_unknown_bits():
    var = _var(default=7)
    var.value = 8
    with pytest.raises(ValidationError):
        var.validate()


def test_serializes_choices():
    data = _var(default=7).to_dict()
    assert data["choices"] == [("Outer", 1), ("Inner", 2), ("Open", 4)]
