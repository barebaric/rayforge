"""Tests for the API argument schema validator."""

from typing import Any, cast

import pytest

from rayforge.core.api import ApiInputError, validate_arguments

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "minLength": 2,
            "maxLength": 8,
        },
        "count": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
        },
        "mode": {"type": "string", "enum": ["auto", "vector"]},
        "uids": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 3,
        },
    },
    "required": ["name"],
}


def test_valid_arguments_pass():
    validate_arguments(
        SCHEMA,
        {
            "name": "part",
            "count": 2,
            "mode": "vector",
            "uids": ["a", "b"],
        },
    )


def test_arguments_must_be_an_object():
    with pytest.raises(ApiInputError, match="must be an object"):
        validate_arguments(SCHEMA, cast(Any, []))


def test_required_properties_are_enforced():
    with pytest.raises(ApiInputError, match="Missing required argument"):
        validate_arguments(SCHEMA, {})


def test_primitive_types_are_enforced():
    with pytest.raises(ApiInputError, match="must be of type integer"):
        validate_arguments(SCHEMA, {"name": "part", "count": True})


def test_enums_are_enforced():
    with pytest.raises(ApiInputError, match="must be one of"):
        validate_arguments(SCHEMA, {"name": "part", "mode": "trace"})


def test_array_items_are_validated():
    with pytest.raises(ApiInputError, match=r"arguments.uids\[1\]"):
        validate_arguments(SCHEMA, {"name": "part", "uids": ["a", 2]})


def test_numeric_bounds_are_enforced():
    with pytest.raises(ApiInputError, match=">= 1"):
        validate_arguments(SCHEMA, {"name": "part", "count": 0})
    with pytest.raises(ApiInputError, match="<= 5"):
        validate_arguments(SCHEMA, {"name": "part", "count": 6})


def test_string_lengths_are_enforced():
    with pytest.raises(ApiInputError, match="at least 2 characters"):
        validate_arguments(SCHEMA, {"name": "a"})
    with pytest.raises(ApiInputError, match="at most 8 characters"):
        validate_arguments(SCHEMA, {"name": "a" * 9})


def test_array_sizes_are_enforced():
    with pytest.raises(ApiInputError, match="at least 1 items"):
        validate_arguments(SCHEMA, {"name": "part", "uids": []})
    with pytest.raises(ApiInputError, match="at most 3 items"):
        validate_arguments(
            SCHEMA, {"name": "part", "uids": ["a", "b", "c", "d"]}
        )
