from types import SimpleNamespace
from typing import Any, cast

import pytest
from gi.repository import Gdk

from rayforge.ui_gtk.canvas.worldsurface import WorldSurface
from rayforge.ui_gtk.canvas2d.surface import WorkSurface

pytestmark = pytest.mark.ui


class _FakeScrollController:
    def __init__(self, unit):
        self._unit = unit

    def get_unit(self):
        return self._unit


def _scroll_surface() -> tuple[Any, dict[str, list]]:
    calls: dict[str, list] = {"pan": [], "zoom": []}
    surface = SimpleNamespace(
        zoom_level=1.0,
        _mouse_pos=(50.0, 50.0),
        _pinch_start_zoom=None,
        _pinch_focus_px=(0.0, 0.0),
        _pan_by_scroll=lambda dx, dy: calls["pan"].append((dx, dy)),
        _zoom_around_pixel=lambda desired, x, y: calls["zoom"].append(
            (desired, x, y)
        ),
    )
    return cast(Any, surface), calls


def test_wheel_scroll_zooms_around_pointer():
    surface, calls = _scroll_surface()
    controller = cast(Any, _FakeScrollController(Gdk.ScrollUnit.WHEEL))

    WorldSurface.on_scroll(surface, controller, 0.0, -1.0)

    assert calls["pan"] == []
    assert len(calls["zoom"]) == 1
    desired, x, y = calls["zoom"][0]
    assert desired == pytest.approx(1.1)
    assert (x, y) == (50.0, 50.0)


def test_horizontal_wheel_scroll_is_ignored():
    surface, calls = _scroll_surface()
    controller = cast(Any, _FakeScrollController(Gdk.ScrollUnit.WHEEL))

    WorldSurface.on_scroll(surface, controller, 2.0, 0.0)

    assert calls["pan"] == []
    assert calls["zoom"] == []


def test_surface_scroll_pans_instead_of_zooming():
    surface, calls = _scroll_surface()
    controller = cast(Any, _FakeScrollController(Gdk.ScrollUnit.SURFACE))

    WorldSurface.on_scroll(surface, controller, 3.0, -4.0)

    assert calls["pan"] == [(3.0, -4.0)]
    assert calls["zoom"] == []


def test_pinch_zooms_from_start_zoom_at_focus():
    surface, calls = _scroll_surface()
    surface.zoom_level = 2.0
    surface._mouse_pos = (20.0, 30.0)

    WorldSurface.on_pinch_begin(surface, None, None)
    WorldSurface.on_pinch_scale_changed(surface, None, 1.5)

    assert calls["zoom"] == [(3.0, 20.0, 30.0)]


def test_work_surface_pinch_suppresses_ops():
    events: list[str] = []
    surface = cast(
        Any,
        SimpleNamespace(
            zoom_level=2.0,
            _mouse_pos=(20.0, 30.0),
            _pinch_start_zoom=None,
            _pinch_focus_px=(0.0, 0.0),
            _suppress_ops=lambda: events.append("suppress"),
            _defer_restore_ops=lambda: events.append("restore"),
            _zoom_around_pixel=lambda desired, x, y: events.append(
                f"zoom:{desired}"
            ),
        ),
    )

    WorkSurface.on_pinch_begin(surface, None, None)
    WorkSurface.on_pinch_scale_changed(surface, None, 1.5)

    assert events == ["suppress", "suppress", "zoom:3.0", "restore"]


def test_pan_by_scroll_converts_pixels_to_world_units():
    pans = []
    surface = cast(
        Any,
        SimpleNamespace(
            pan_x_mm=2.0,
            pan_y_mm=3.0,
            get_view_scale=lambda: (2.0, 4.0),
            set_pan=lambda x, y: pans.append((x, y)),
        ),
    )

    WorldSurface._pan_by_scroll(surface, 10.0, -20.0)

    assert pans == [(7.0, 8.0)]


def test_clamp_zoom_respects_limits():
    renderer = SimpleNamespace(
        get_base_pixels_per_mm=lambda width, height: 10.0
    )
    surface = cast(
        Any,
        SimpleNamespace(
            zoom_level=1.0,
            MIN_ZOOM_FACTOR=0.1,
            MAX_PIXELS_PER_MM=100.0,
            get_width=lambda: 100,
            get_height=lambda: 100,
            _axis_renderer=renderer,
        ),
    )

    assert WorldSurface._clamp_zoom(surface, 0.01) == pytest.approx(0.1)
    assert WorldSurface._clamp_zoom(surface, 20.0) == pytest.approx(10.0)
