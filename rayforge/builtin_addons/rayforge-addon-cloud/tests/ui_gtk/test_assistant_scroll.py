# flake8: noqa: E402
"""UI behavior of the Ask Rayforge assistant panel."""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    pytest.skip(
        "DISPLAY not set on Linux, skipping UI tests. Run with xvfb-run.",
        allow_module_level=True,
    )

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Graphene", "1.0")
from gi.repository import GLib, Graphene, Gtk
from raycloud import settings as settings_module
from raycloud.quota import QuotaReport, QuotaResource
from raycloud.services.assistant.panel import AssistantPanel
from raycloud.settings import load_settings

pytestmark = pytest.mark.ui


def _pump(seconds: float = 0.2) -> None:
    end = time.monotonic() + seconds
    context = GLib.main_context_default()
    while time.monotonic() < end:
        while context.pending():
            context.iteration(False)
        time.sleep(0.005)


def _bottom(panel) -> float:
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


def _fill(panel) -> None:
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


def test_footer_is_scrolled_into_view(panel):
    panel._ensure_answer_bubble()
    panel._append_answer("answer line\n" * 200)
    panel._flush_answer()
    quota = QuotaReport(
        plan="free",
        resources={
            "requests": QuotaResource(
                service="assistant",
                resource="requests",
                used=2,
                limit=20,
                resets_at="2026-12-12T00:00:00+00:00",
                retry_after=100,
            )
        },
    )
    assert panel._answer_bubble is not None
    assert panel._answer_body is not None
    panel._add_footer(
        panel._answer_bubble,
        panel._answer_body,
        datetime.now(),
        quota,
    )
    panel._scroll_to_end()
    _pump(0.3)

    adjustment = panel._scrolled.get_vadjustment()
    bottom = adjustment.get_upper() - adjustment.get_page_size()
    assert abs(adjustment.get_value() - bottom) < 2
    footer = panel._answer_bubble.get_last_child()
    assert footer is not None
    ok, point = footer.compute_point(
        panel._scrolled, Graphene.Point().init(0.0, 0.0)
    )
    assert ok
    assert point.y < adjustment.get_page_size()


def test_first_send_asks_for_consent(panel, monkeypatch, tmp_path):
    settings_path = tmp_path / "settings.yaml"
    monkeypatch.setattr(
        settings_module, "_settings_path", lambda: settings_path
    )
    panel._entry.set_text("hello")
    panel._send_question = MagicMock()
    with patch(
        "raycloud.services.assistant.panel.Adw.AlertDialog"
    ) as dialog_cls:
        dialog = dialog_cls.return_value
        panel._on_send()
        panel._send_question.assert_not_called()
        on_response = dialog.connect.call_args.args[1]
        on_response(dialog, "agree")
        panel._send_question.assert_called_once_with("hello")
    assert load_settings().assistant_consent_date


def test_final_answer_restores_following_for_the_footer(panel):
    panel._ensure_answer_bubble()
    panel._append_answer("answer line\n" * 200)
    panel._flush_answer()
    quota = QuotaReport(
        plan="free",
        resources={
            "requests": QuotaResource(
                service="assistant",
                resource="requests",
                used=2,
                limit=20,
                resets_at="2026-12-12T00:00:00+00:00",
                retry_after=100,
            )
        },
    )

    original_flush = panel._flush_answer

    def finalize_with_shrink():
        panel._auto_scroll = False
        original_flush()

    panel._flush_answer = finalize_with_shrink
    panel._on_answer(("answer line\n" * 200, quota))
    _pump(0.5)

    adjustment = panel._scrolled.get_vadjustment()
    assert panel._auto_scroll
    assert (
        abs(
            adjustment.get_value()
            - (adjustment.get_upper() - adjustment.get_page_size())
        )
        < 2
    )
    footer = panel._answer_bubble.get_last_child()
    assert footer is not None
    ok, point = footer.compute_point(
        panel._scrolled, Graphene.Point().init(0.0, 0.0)
    )
    assert ok
    assert point.y < adjustment.get_page_size()
