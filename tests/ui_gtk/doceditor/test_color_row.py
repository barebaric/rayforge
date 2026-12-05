"""Tests for the shared color row."""

import pytest
from gi.repository import Gdk

from rayforge.ui_gtk.doceditor.color_row import ColorRow, laser_fallback_color


def _rgba(color: str) -> Gdk.RGBA:
    rgba = Gdk.RGBA()
    rgba.parse(color)
    return rgba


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
    rgba = row._button.get_rgba()
    assert (round(rgba.red * 255), round(rgba.blue * 255)) == (0xFF, 0xFF)


@pytest.mark.ui
def test_choosing_a_color_reports_it(row, changes):
    row._button.set_rgba(_rgba("#abcdef"))

    assert changes == ["#abcdef"]


@pytest.mark.ui
def test_the_clear_button_reports_none(row, changes):
    row._button.set_rgba(_rgba("#abcdef"))
    changes.clear()

    row._clear_button.emit("clicked")

    assert changes == [None]


@pytest.mark.ui
def test_clearing_returns_the_swatch_to_the_fallback(row):
    row._button.set_rgba(_rgba("#abcdef"))
    row._clear_button.emit("clicked")

    rgba = row._button.get_rgba()
    assert (round(rgba.red * 255), round(rgba.blue * 255)) == (0xFF, 0xFF)


@pytest.mark.ui
def test_the_clear_button_is_only_live_while_a_color_is_set(row):
    """Clearing nothing is not an action, so it is not offered."""
    assert not row._clear_button.get_sensitive()

    row._button.set_rgba(_rgba("#abcdef"))
    assert row._clear_button.get_sensitive()

    row._clear_button.emit("clicked")
    assert not row._clear_button.get_sensitive()


@pytest.mark.ui
def test_setting_the_color_does_not_report_it(row, changes):
    """The model telling the row what it is must not echo back."""
    row.set_color("#123456")

    assert changes == []


@pytest.mark.ui
def test_the_laser_color_is_the_fallback_when_nothing_names_one():
    """The swatch must show the color the toolpath will really use."""
    assert laser_fallback_color().startswith("#")
