"""Shared test helpers for intent stage tests."""

from __future__ import annotations

from rayforge.core.doc import Doc
from rayforge.core.step import Step
from rayforge.core.workpiece import WorkPiece


class _TestStep(Step):
    """
    Concrete ``Step`` subclass for tests.  ``Step`` is normally
    subclassed by addons (ContourStep, FrameStep, ...); the generic
    base exposes every attribute the IntentBuilder consumes.  The
    position-sensitive flag is overridable per-instance via
    ``_position_sensitive``.
    """

    def __init__(self, name: str = "test", position_sensitive: bool = False):
        super().__init__(typelabel="test", name=name)
        self._position_sensitive = position_sensitive

    def is_position_sensitive(self) -> bool:
        return self._position_sensitive


def _make_doc(step: _TestStep, *workpieces: WorkPiece) -> Doc:
    doc = Doc()
    layer = doc.setups[0]
    wf = layer.workflows[0]
    assert wf is not None
    for wp in workpieces:
        layer.add_child(wp)
    wf.add_step(step)
    return doc
