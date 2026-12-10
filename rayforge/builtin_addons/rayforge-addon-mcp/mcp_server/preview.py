"""Render the visible canvas to PNG bytes."""

from __future__ import annotations

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Graphene", "1.0")

from gi.repository import Graphene, Gtk  # noqa: E402


def snapshot_widget_png(widget: Gtk.Widget) -> bytes:
    """Render a mapped widget to PNG bytes. Call on the main thread."""
    width = widget.get_width()
    height = widget.get_height()
    if width <= 0 or height <= 0:
        raise RuntimeError("The canvas is not visible")
    paintable = Gtk.WidgetPaintable.new(widget)
    snapshot = Gtk.Snapshot.new()
    paintable.snapshot(snapshot, width, height)
    node = snapshot.to_node()
    if node is None:
        raise RuntimeError("The canvas rendered nothing")
    native = widget.get_native()
    if native is None:
        raise RuntimeError("The canvas has no native surface")
    renderer = native.get_renderer()
    if renderer is None:
        raise RuntimeError("The canvas has no renderer")
    bounds = Graphene.Rect().init(0, 0, width, height)
    texture = renderer.render_texture(node, bounds)
    return texture.save_to_png_bytes().get_data()
