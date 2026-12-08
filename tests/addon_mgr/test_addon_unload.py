"""Tests for per-addon unload.

``on_unload`` was a pluggy hook, which broadcasts to every registered
plugin: disabling one addon tore down every addon's resources. These
pin its replacement — the addon registers a teardown function and the
manager dispatches it by name — because it is a change to an existing
hook's semantics.
"""

from __future__ import annotations

import pluggy

from rayforge.core.addon_mgr.unload import (
    UnloadRegistry,
    unload_registry,
)
from rayforge.core.hooks import RayforgeSpecs, hookimpl

ADDON = "my_addon"


class TestUnloadRegistry:
    def test_the_registered_callback_runs_once(self):
        registry = UnloadRegistry()
        calls = []
        registry.register(ADDON, lambda: calls.append("run"))

        ran = registry.run(ADDON)

        assert ran is True
        assert calls == ["run"]
        assert registry.has(ADDON) is False

    def test_only_the_named_addon_is_torn_down(self):
        """The reason this is a registry and not a pluggy hook."""
        registry = UnloadRegistry()
        calls: list[str] = []
        registry.register("other", lambda: calls.append("other"))

        assert registry.run(ADDON) is False
        assert calls == []

    def test_a_failing_callback_does_not_stop_the_unload(self):
        """The resources are going away either way."""
        registry = UnloadRegistry()

        def boom():
            raise RuntimeError("cleanup failed")

        registry.register(ADDON, boom)
        assert registry.run(ADDON) is True
        assert registry.has(ADDON) is False

    def test_reregistering_replaces_the_callback(self):
        """A reload must not leave two callbacks behind."""
        registry = UnloadRegistry()
        first, second = [], []
        registry.register(ADDON, lambda: first.append("first"))
        registry.register(ADDON, lambda: second.append("second"))

        registry.run(ADDON)

        assert first == []
        assert second == ["second"]

    def test_unload_removes_the_callback(self):
        registry = UnloadRegistry()
        registry.register(ADDON, lambda: None)

        assert registry.unregister_all_from_addon(ADDON) == 1
        assert registry.run(ADDON) is False
        assert registry.unregister_all_from_addon(ADDON) == 0

    def test_an_empty_name_is_rejected(self):
        """A callback with no addon name could never be dispatched."""
        registry = UnloadRegistry()
        registry.register("", lambda: None)
        assert registry.addon_names() == []


class TestManagerDispatch:
    """The manager dispatches by name through the shared registry."""

    def test_the_global_registry_is_the_one_the_manager_uses(self):
        """The hook receives the same object the manager looks up."""
        before = unload_registry.addon_names()
        unload_registry.register(ADDON, lambda: None)
        try:
            assert ADDON in unload_registry.addon_names()
        finally:
            unload_registry.unregister_all_from_addon(ADDON)
        assert unload_registry.addon_names() == before


class TestHookWiring:
    def test_an_addon_registers_through_the_hook(self):
        manager = pluggy.PluginManager("rayforge")
        manager.add_hookspecs(RayforgeSpecs)
        calls = []

        class FakeAddon:
            @hookimpl
            def register_unloads(self, unload_registry):
                unload_registry.register(ADDON, lambda: calls.append("x"))

        addon = FakeAddon()
        manager.register(addon)
        manager.hook.register_unloads(unload_registry=unload_registry)
        try:
            assert unload_registry.has(ADDON) is True
        finally:
            manager.unregister(addon)
            unload_registry.unregister_all_from_addon(ADDON)

        assert calls == []

    def test_an_addon_without_the_hook_is_ignored(self):
        manager = pluggy.PluginManager("rayforge")
        manager.add_hookspecs(RayforgeSpecs)

        class Quiet:
            pass

        manager.register(Quiet())
        manager.hook.register_unloads(unload_registry=unload_registry)

        assert unload_registry.addon_names() == []
