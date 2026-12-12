"""Tests for the built-in versioned APIs."""

from rayforge.core.api import ApiRegistry
from rayforge.core.api.builtin import (
    BUILTIN_APIS,
    register_builtin_apis,
)

EXPECTED = {
    ("canvas", 1): {"preview"},
    ("document", 1): {
        "get",
        "import_file",
        "transform_items",
        "delete_items",
    },
    ("history", 1): {"undo", "redo"},
    ("project", 1): {"save"},
    ("recipe", 1): {"list", "apply"},
    ("step", 1): {
        "list_types",
        "add",
        "remove",
        "describe",
        "set",
    },
    ("workflow", 1): {"list_types", "add", "set"},
}


def test_each_builtin_api_has_its_own_version_and_operations():
    actual = {
        (api.name, api.version): set(api.operations) for api in BUILTIN_APIS
    }

    assert actual == EXPECTED


def test_the_registry_accepts_every_builtin_api():
    registry = ApiRegistry()

    register_builtin_apis(registry)

    assert len(registry.all()) == len(EXPECTED)
    for name, version in EXPECTED:
        assert registry.get(name, version) is not None


def test_registering_twice_is_safe():
    registry = ApiRegistry()

    register_builtin_apis(registry)
    register_builtin_apis(registry)

    assert len(registry.all()) == len(EXPECTED)
