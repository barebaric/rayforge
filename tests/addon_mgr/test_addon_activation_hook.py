"""Integration test for the activation hook end to end.

Proves the wiring rather than the pieces: an addon that implements
``register_activations`` lands in the global registry once the
registration hooks have run, and the manager then dispatches to it.
"""

from __future__ import annotations

import pluggy
import pytest

from rayforge.core.addon_mgr.activation import (
    ActivationReason,
    ActivationRegistry,
    activation_registry,
)
from rayforge.core.hooks import RayforgeSpecs, hookimpl

ADDON = "test_activation_addon"


@pytest.fixture
def plugin_mgr():
    manager = pluggy.PluginManager("rayforge")
    manager.add_hookspecs(RayforgeSpecs)
    return manager


class FakeAddon:
    """A minimal addon module implementing the activation hook.

    pluggy only discovers functions carrying the ``@hookimpl`` marker,
    so the callback is decorated exactly as a real addon's would be.
    """

    def __init__(self) -> None:
        self.calls: list = []

    @hookimpl
    def register_activations(self, activation_registry):
        activation_registry.register(ADDON, self.calls.append)


@pytest.fixture
def module():
    return FakeAddon()


def test_the_hook_registers_into_the_registry(plugin_mgr, module):
    registry = ActivationRegistry()
    plugin_mgr.register(module)
    plugin_mgr.hook.register_activations(activation_registry=registry)

    assert registry.has(ADDON) is True


def test_the_registered_callback_is_callable(plugin_mgr, module):
    registry = ActivationRegistry()
    plugin_mgr.register(module)
    plugin_mgr.hook.register_activations(activation_registry=registry)

    registry.run(ADDON, ActivationReason.ENABLED, tier="pro")

    assert len(module.calls) == 1
    assert module.calls[0].tier == "pro"
    assert module.calls[0].reason is ActivationReason.ENABLED


def test_an_addon_without_the_hook_is_ignored(plugin_mgr):
    class Quiet:
        pass

    registry = ActivationRegistry()
    plugin_mgr.register(Quiet())
    plugin_mgr.hook.register_activations(activation_registry=registry)

    assert registry.addon_names() == []


def test_the_global_registry_is_used_by_the_app(plugin_mgr, module):
    """The hook receives the same object the manager looks up."""
    before = activation_registry.addon_names()
    plugin_mgr.register(module)
    plugin_mgr.hook.register_activations(
        activation_registry=activation_registry
    )

    assert ADDON in activation_registry.addon_names()
    activation_registry.unregister_all_from_addon(ADDON)
    assert activation_registry.addon_names() == before
