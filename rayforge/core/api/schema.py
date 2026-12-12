"""A small JSON Schema validator for API operation arguments.

The layer intentionally supports only the subset the built-in APIs use:
primitive types, enums, numeric and length bounds, arrays, objects, and
required properties.
"""

from typing import Any

from .errors import ApiInputError


def _matches_type(value: Any, expected: str) -> bool:
    """Check a JSON value against a JSON Schema primitive type."""
    if expected == "string":
        return isinstance(value, str)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_bounds(value: Any, schema: dict[str, Any], path: str) -> None:
    """Applies the numeric, string-length, and array-size bounds."""
    if _is_number(value):
        minimum = schema.get("minimum")
        if _is_number(minimum) and value < minimum:
            raise ApiInputError(f"'{path}' must be >= {minimum}")
        maximum = schema.get("maximum")
        if _is_number(maximum) and value > maximum:
            raise ApiInputError(f"'{path}' must be <= {maximum}")
    if isinstance(value, str):
        min_length = schema.get("minLength")
        if isinstance(min_length, int) and len(value) < min_length:
            raise ApiInputError(
                f"'{path}' must be at least {min_length} characters"
            )
        max_length = schema.get("maxLength")
        if isinstance(max_length, int) and len(value) > max_length:
            raise ApiInputError(
                f"'{path}' must be at most {max_length} characters"
            )
    if isinstance(value, list):
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and len(value) < min_items:
            raise ApiInputError(
                f"'{path}' must have at least {min_items} items"
            )
        max_items = schema.get("maxItems")
        if isinstance(max_items, int) and len(value) > max_items:
            raise ApiInputError(
                f"'{path}' must have at most {max_items} items"
            )


def _validate_value(value: Any, schema: dict[str, Any], path: str) -> None:
    """Validates one value against the supported schema subset."""
    expected = schema.get("type")
    if isinstance(expected, list):
        if not any(_matches_type(value, item) for item in expected):
            raise ApiInputError(f"'{path}' must be one of {expected}")
    elif isinstance(expected, str) and not _matches_type(value, expected):
        raise ApiInputError(f"'{path}' must be of type {expected}")

    choices = schema.get("enum")
    if isinstance(choices, list) and value not in choices:
        raise ApiInputError(f"'{path}' must be one of {choices}")

    _validate_bounds(value, schema, path)

    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        item_schema = schema["items"]
        for index, item in enumerate(value):
            _validate_value(item, item_schema, f"{path}[{index}]")

    if isinstance(value, dict):
        _validate_object(value, schema, path, schema.get("properties", {}))


def _validate_object(
    arguments: dict[str, Any],
    schema: dict[str, Any],
    path: str,
    properties: dict[str, Any],
) -> None:
    """Validates the required keys and known values of an object."""
    for key in schema.get("required", []):
        if key not in arguments:
            raise ApiInputError(f"Missing required argument '{key}'")
    for key, value in arguments.items():
        prop_schema = properties.get(key)
        if isinstance(prop_schema, dict):
            _validate_value(value, prop_schema, f"{path}.{key}")


def validate_arguments(
    schema: dict[str, Any], arguments: dict[str, Any]
) -> None:
    """Raises :class:`ApiInputError` when arguments do not fit."""
    if not isinstance(arguments, dict):
        raise ApiInputError("Arguments must be an object")
    _validate_object(
        arguments, schema, "arguments", schema.get("properties", {})
    )
