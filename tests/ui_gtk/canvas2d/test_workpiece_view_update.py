"""Tests for re-rendering the base image on view scale changes."""

from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import pytest

from rayforge.core.workpiece import WorkPiece
from rayforge.ui_gtk.canvas.element import CanvasElement
from rayforge.ui_gtk.canvas2d.elements.workpiece import WorkPieceElement


@pytest.fixture
def trigger_update(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(CanvasElement, "trigger_update", mock)
    return mock


def _make_element(rendered_ppm: float) -> WorkPieceElement:
    element = WorkPieceElement.__new__(WorkPieceElement)
    element.data = cast(WorkPiece, SimpleNamespace(name="Test"))
    element._rendered_ppm = rendered_ppm
    return element


@pytest.mark.ui
@pytest.mark.parametrize(
    "rendered_ppm, new_ppm, expected",
    [
        (0.0, 5.0, True),
        (10.0, 20.0, True),
        (10.0, 10.0, False),
        (10.0, 9.5, False),
        (10.0, 7.5, False),
        (10.0, 7.4, True),
        (10.0, 1.0, True),
    ],
)
def test_trigger_view_update_rerenders_on_zoom_changes(
    trigger_update, rendered_ppm, new_ppm, expected
):
    element = _make_element(rendered_ppm)

    assert element.trigger_view_update(new_ppm) is expected
    if expected:
        trigger_update.assert_called_once()
        assert element._rendered_ppm == new_ppm
    else:
        trigger_update.assert_not_called()
        assert element._rendered_ppm == rendered_ppm


@pytest.mark.ui
def test_trigger_view_update_ignores_invalid_scale(trigger_update):
    element = _make_element(10.0)

    assert element.trigger_view_update(0.0) is False
    trigger_update.assert_not_called()
