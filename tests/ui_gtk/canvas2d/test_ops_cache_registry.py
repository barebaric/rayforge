import gc
import weakref
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from rayforge.ui_gtk.canvas2d.ops_cache_registry import OpsCacheRegistry

if TYPE_CHECKING:
    from rayforge.ui_gtk.canvas2d.elements.workpiece import (
        WorkPieceElement,
    )


class _FakeElement:
    def __init__(self, uid: str):
        self.data = SimpleNamespace(uid=uid)
        self.cleared = False

    def clear_all_ops_caches(self):
        self.cleared = True


def _register(registry: OpsCacheRegistry, element: _FakeElement):
    registry.register(cast("WorkPieceElement", element))


def test_registry_does_not_keep_elements_alive():
    registry = OpsCacheRegistry()
    element = _FakeElement("wp-1")
    _register(registry, element)
    assert registry.live_element_count() == 1

    ref = weakref.ref(element)
    del element
    gc.collect()

    assert ref() is None
    assert registry.live_element_count() == 0


def test_dead_elements_are_pruned_during_eviction():
    registry = OpsCacheRegistry(max_bytes=0)
    stale = _FakeElement("wp-stale")
    _register(registry, stale)
    registry.add("wp-stale", "step-1", 10)
    del stale
    gc.collect()

    current = _FakeElement("wp-current")
    _register(registry, current)
    registry.add("wp-current", "step-1", 10)

    assert current.cleared is False
    assert registry.live_element_count() == 1
    assert registry.total_bytes == 10
