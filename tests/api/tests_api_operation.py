"""Tests for one API operation definition."""

from typing import Any, cast

import pytest

from rayforge.core.api import ApiOperation


class Params:
    """A stand-in parameter type."""


class Result:
    """A stand-in result type."""


async def _handler(context, params):
    return params


def test_an_operation_describes_its_contract():
    operation = ApiOperation(
        name="run",
        title="Run",
        description="Runs the operation.",
        handler=_handler,
        params_type=Params,
        result_type=Result,
        read_only=True,
        idempotent=True,
        required_context=frozenset({"editor"}),
    )

    assert operation.params_type is Params
    assert operation.result_type is Result
    assert operation.read_only is True
    assert operation.required_context == frozenset({"editor"})


def test_an_operation_name_is_lowercase():
    with pytest.raises(ValueError, match="Invalid API operation name"):
        ApiOperation(
            name="Run",
            title="Run",
            description="",
            handler=_handler,
        )


def test_params_type_must_be_a_class_or_none():
    with pytest.raises(TypeError, match="params_type"):
        ApiOperation(
            name="run",
            title="Run",
            description="",
            handler=_handler,
            params_type=cast(Any, "not a class"),
        )
