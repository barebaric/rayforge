"""Tests for the per-addon activation registry.

Activation is what lets an addon set itself up when it is enabled at
runtime, which the startup-only lifecycle hooks cannot do. These cover
the dispatch itself: one addon at a time, failures contained, and
cleanup on unload.
"""

from __future__ import annotations

from rayforge.core.addon_mgr.activation import (
    ActivationReason,
    ActivationRegistry,
)

ADDON = "my_addon"


def test_a_registered_callback_receives_its_context():
    registry = ActivationRegistry()
    seen = []
    registry.register(ADDON, seen.append)

    ran = registry.run(ADDON, ActivationReason.ENABLED, tier="pro")

    assert ran is True
    assert len(seen) == 1
    assert seen[0].addon_name == ADDON
    assert seen[0].reason is ActivationReason.ENABLED
    assert seen[0].tier == "pro"


def test_only_the_named_addon_is_activated():
    """The reason this is a registry and not a pluggy hook."""
    registry = ActivationRegistry()
    other_calls = []
    mine_calls = []
    registry.register("other", other_calls.append)

    registry.run(ADDON, ActivationReason.STARTUP)

    assert other_calls == []
    assert mine_calls == []


def test_an_addon_without_a_callback_is_a_no_op():
    registry = ActivationRegistry()
    assert registry.run(ADDON, ActivationReason.STARTUP) is False


def test_a_failing_callback_does_not_propagate():
    """The addon is already loaded; a crash must not undo that."""
    registry = ActivationRegistry()

    def boom(_context):
        raise RuntimeError("setup blew up")

    registry.register(ADDON, boom)
    assert registry.run(ADDON, ActivationReason.STARTUP) is True


def test_a_failing_callback_still_allows_activation_later():
    registry = ActivationRegistry()
    calls = []

    def flaky(context):
        calls.append(context.reason)
        if len(calls) == 1:
            raise RuntimeError("first time only")

    registry.register(ADDON, flaky)
    registry.run(ADDON, ActivationReason.STARTUP)
    registry.run(ADDON, ActivationReason.ENABLED)
    assert calls == [ActivationReason.STARTUP, ActivationReason.ENABLED]


def test_reregistering_replaces_the_callback():
    """A reload must not leave two callbacks behind."""
    registry = ActivationRegistry()
    first, second = [], []
    registry.register(ADDON, first.append)
    registry.register(ADDON, second.append)

    registry.run(ADDON, ActivationReason.STARTUP)

    assert first == []
    assert len(second) == 1


def test_unload_removes_the_callback():
    registry = ActivationRegistry()
    registry.register(ADDON, lambda _c: None)

    assert registry.unregister_all_from_addon(ADDON) == 1
    assert registry.run(ADDON, ActivationReason.STARTUP) is False
    assert registry.unregister_all_from_addon(ADDON) == 0


def test_an_empty_name_is_rejected():
    """A callback with no addon name could never be dispatched."""
    registry = ActivationRegistry()
    registry.register("", lambda _c: None)
    assert registry.addon_names() == []


def test_the_activated_signal_fires_once_per_run():
    registry = ActivationRegistry()
    registry.register(ADDON, lambda _c: None)
    fired = []

    def handler(sender, addon_name=None):
        fired.append(addon_name)

    registry.activated.connect(handler)

    registry.run(ADDON, ActivationReason.STARTUP)
    registry.run(ADDON, ActivationReason.STARTUP)

    assert fired == [ADDON, ADDON]


def test_the_signal_does_not_fire_for_a_failing_callback():
    registry = ActivationRegistry()

    def boom(_context):
        raise RuntimeError("no")

    registry.register(ADDON, boom)
    fired = []

    def handler(sender, addon_name=None):
        fired.append(addon_name)

    registry.activated.connect(handler)

    registry.run(ADDON, ActivationReason.STARTUP)

    assert fired == []


def test_has_reports_registration():
    registry = ActivationRegistry()
    assert registry.has(ADDON) is False
    registry.register(ADDON, lambda _c: None)
    assert registry.has(ADDON) is True
