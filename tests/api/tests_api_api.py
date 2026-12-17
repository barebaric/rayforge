"""Tests for one versioned API definition."""

import pytest

from rayforge.core.api import Api, ApiOperation


async def _handler(context, params):
    return params


def _operation(name="run"):
    return ApiOperation(
        name=name,
        title="Run",
        description="Runs the operation.",
        handler=_handler,
    )


def test_a_valid_api_exposes_its_qualified_name():
    api = Api(
        name="example",
        version=2,
        title="Example",
        description="An example API.",
        operations={"run": _operation()},
    )

    assert api.qualified_name == "example.v2"
    operation = api.get_operation("run")
    assert operation is not None
    assert operation.name == "run"
    assert api.get_operation("missing") is None


def test_an_api_needs_a_lowercase_name():
    with pytest.raises(ValueError, match="Invalid API name"):
        Api(
            name="Example",
            version=1,
            title="Example",
            description="",
            operations={"run": _operation()},
        )


def test_an_api_version_must_be_positive():
    with pytest.raises(ValueError, match="version"):
        Api(
            name="example",
            version=0,
            title="Example",
            description="",
            operations={"run": _operation()},
        )


def test_an_api_version_cannot_be_a_boolean():
    with pytest.raises(ValueError, match="version"):
        Api(
            name="example",
            version=True,
            title="Example",
            description="",
            operations={"run": _operation()},
        )


def test_an_api_needs_at_least_one_operation():
    with pytest.raises(ValueError, match="at least one operation"):
        Api(
            name="example",
            version=1,
            title="Example",
            description="",
            operations={},
        )


def test_operation_keys_must_match_their_names():
    with pytest.raises(ValueError, match="does not match"):
        Api(
            name="example",
            version=1,
            title="Example",
            description="",
            operations={"other": _operation("run")},
        )


def test_replacement_metadata_is_python_native():
    api = Api(
        name="example",
        version=1,
        title="Example",
        description="An example API.",
        operations={"run": _operation()},
        replaced_by=("example", 2),
    )

    assert api.replaced_by == ("example", 2)
    assert api.deprecated is False
