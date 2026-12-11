# flake8: noqa: E402
"""Scroll-follow behavior of the Ask Rayforge assistant panel."""

from __future__ import annotations

import os
import sys
import time

import pytest

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    pytest.skip(
        "DISPLAY not set on Linux, skipping UI tests. Run with xvfb-run.",
        allow_module_level=True,
    )

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib, Gtk
from raycloud.services.assistant.panel import AssistantPanel

pytestmark = pytest.mark.ui


def _pump(seconds: float = 0.2) -> None:
    end = time.monotonic() + seconds
    context = GLib.main_context_default()
    while time.monotonic() < end:
        while context.pending():
            context.iteration(False)
        time.sleep(0.005)


def _bottom(panel: AssistantPanel) -> float:
    adjustment = panel._scrolled.get_vadjustment()
    return adjustment.get_upper() - adjustment.get_page_size()


@pytest.fixture
def panel():
    settings = Gtk.Settings.get_default()
    assert settings is not None
    settings.set_property("gtk-enable-animations", False)
    window = Gtk.Window()
    window.set_default_size(700, 420)
    panel = AssistantPanel()
    window.set_child(panel)
    window.present()
    _pump()
    yield panel
    window.destroy()
    _pump(0.1)


def _fill(panel: AssistantPanel) -> None:
    for _ in range(30):
        panel._bubble("assistant", "filler line\n" * 4)
    _pump()


def test_scrolling_up_stops_following_while_an_answer_streams(panel):
    _fill(panel)
    adjustment = panel._scrolled.get_vadjustment()
    assert _bottom(panel) > 0
    assert abs(adjustment.get_value() - _bottom(panel)) < 2
    assert panel._auto_scroll

    adjustment.set_value(0)
    _pump(0.1)
    assert not panel._auto_scroll

    for _ in range(5):
        panel._append_answer("more text " * 30 + "\n\n")
        panel._flush_answer()
        _pump(0.1)
    assert adjustment.get_value() < 1

    adjustment.set_value(_bottom(panel))
    _pump(0.1)
    assert panel._auto_scroll
    panel._append_answer("followed " * 40)
    panel._flush_answer()
    _pump()
    assert abs(adjustment.get_value() - _bottom(panel)) < 2


def test_folding_thinking_keeps_following_the_answer(panel):
    panel._ensure_answer_bubble()
    for _ in range(60):
        panel._append_reasoning("thinking line\n")
    panel._bubble("assistant", "long answer line\n" * 300)
    _pump()
    adjustment = panel._scrolled.get_vadjustment()
    assert abs(adjustment.get_value() - _bottom(panel)) < 2

    panel._fold_reasoning_once()
    _pump(0.5)
    assert panel._auto_scroll
    assert abs(adjustment.get_value() - _bottom(panel)) < 2

    panel._append_answer("streamed answer\n" * 100)
    panel._flush_answer()
    _pump()
    assert panel._auto_scroll
    assert abs(adjustment.get_value() - _bottom(panel)) < 2
