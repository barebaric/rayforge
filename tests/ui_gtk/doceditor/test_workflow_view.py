"""UI tests for the workflow panel box."""

from unittest.mock import MagicMock

import pytest

from rayforge.core.doc import Doc
from rayforge.core.layer import Layer
from rayforge.core.step import Step
from rayforge.ui_gtk.doceditor.workflow_view import WorkflowView


@pytest.mark.ui
def test_workflow_view_updates_when_a_step_is_added(ui_context_initializer):
    layer = Layer("Layer")
    workflow = layer.workflows[0]
    doc = Doc()
    doc.set_children([])
    doc.add_layer(layer)
    view = WorkflowView(MagicMock(), workflow)

    workflow.add_step(Step(typelabel="Contour", name="Cut"))

    assert len(list(view.step_list.draglist)) == 1
