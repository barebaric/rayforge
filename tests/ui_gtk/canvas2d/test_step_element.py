"""Tests for the canvas StepElement visibility rules."""

from unittest.mock import MagicMock

import pytest

from rayforge.core.doc import Doc
from rayforge.core.step import Step
from rayforge.ui_gtk.canvas2d.elements.step import StepElement


@pytest.mark.ui
def test_workflow_visibility_controls_its_steps(ui_context_initializer):
    workflow = Doc().workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    workflow.add_step(step)
    element = StepElement(step=step, pipeline=MagicMock())

    assert element.visible is True

    workflow.set_enabled(False)
    assert element.visible is False

    workflow.set_enabled(True)
    assert element.visible is True

    workflow.set_visible(False)
    assert element.visible is False

    workflow.set_visible(True)
    assert element.visible is True
