"""Tests for one API operation definition."""

from typing import Any, cast

import pytest

from rayforge.core.api import ApiOperation


async def _handler(context, arguments):
    return arguments


def test_an_operation_describes_its_contract():
    operation = ApiOperation(
        name="run",
        title="Run",
        description="Runs the operation.",
        input_schema={"type": "object", "properties": {}},
        handler=_handler,
        read_only=True,
        idempotent=True,
        required_context=frozenset({"editor"}),
    )

    described = operation.describe()

    assert described["name"] == "run"
    assert described["read_only"] is True
    assert described["required_context"] == ["editor"]
    assert "handler" not in described


def test_an_operation_name_is_lowercase():
    with pytest.raises(ValueError, match="Invalid API operation name"):
        ApiOperation(
            name="Run",
            title="Run",
            description="",
            input_schema={},
            handler=_handler,
        )


def test_an_operation_schema_must_be_a_dictionary():
    with pytest.raises(TypeError, match="input_schema"):
        ApiOperation(
            name="run",
            title="Run",
            description="",
            input_schema=cast(Any, []),
            handler=_handler,
        )
