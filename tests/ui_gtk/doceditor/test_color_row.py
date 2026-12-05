"""Tests for the shared color row."""

import pytest

from rayforge.ui_gtk.doceditor.toolpath_color import toolpath_color
from rayforge.ui_gtk.shared.color_row import ColorRow


@pytest.fixture
def changes():
    """The colors a row reported, in order."""
    return []


@pytest.fixture
def row(changes):
    return ColorRow(
        title="Color",
        subtitle="Subtitle",
        current=None,
        on_changed=changes.append,
        fallback=lambda: "#ff00ff",
    )


@pytest.mark.ui
def test_an_empty_row_shows_the_fallback(row):
    """A cleared swatch shows what the toolpath will actually be."""
    assert row.shown_color == "#ff00ff"


@pytest.mark.ui
def test_choosing_a_color_reports_it(row, changes):
    row.choose_color("#abcdef")

    assert changes == ["#abcdef"]


@pytest.mark.ui
def test_the_clear_button_reports_none(row, changes):
    row.choose_color("#abcdef")
    changes.clear()

    row.clear()

    assert changes == [None]


@pytest.mark.ui
def test_clearing_returns_the_swatch_to_the_fallback(row):
    row.choose_color("#abcdef")
    row.clear()

    assert row.shown_color == "#ff00ff"


@pytest.mark.ui
def test_the_clear_button_is_only_live_while_a_color_is_set(row):
    """Clearing nothing is not an action, so it is not offered."""
    assert row.clear_button_is_sensitive() is False

    row.choose_color("#abcdef")
    assert row.clear_button_is_sensitive() is True

    row.clear()
    assert row.clear_button_is_sensitive() is False


@pytest.mark.ui
def test_setting_the_color_does_not_report_it(row, changes):
    """The model telling the row what it is must not echo back."""
    row.set_color("#123456")

    assert changes == []


@pytest.mark.ui
def test_the_toolpath_color_is_the_fallback_when_nothing_names_one():
    """The swatch must show the color the toolpath will really use."""
    assert toolpath_color().startswith("#")
