"""UI tests for the workflow property provider."""

from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from rayforge.core.doc import Doc
from rayforge.core.layer import Layer
from rayforge.core.step import Step
from rayforge.ui_gtk.doceditor.property_providers.transform import (
    TransformPropertyProvider,
)
from rayforge.ui_gtk.doceditor.property_providers.workflow import (
    WorkflowPropertyProvider,
)


@pytest.mark.ui
def test_shows_the_standard_workflow_step_list(ui_context_initializer):
    layer = Layer("Layer")
    workflow = layer.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    workflow.add_step(step)
    doc = Doc()
    doc.set_children([])
    doc.add_layer(layer)
    provider = WorkflowPropertyProvider()
    provider.create_widgets()

    provider.update_widgets(MagicMock(), [workflow])

    assert provider._step_list is not None
    rows = list(provider._step_list.draglist)
    assert len(rows) == 1
    assert cast(Any, rows[0]).stepbox.step is step


@pytest.mark.ui
def test_workflow_has_no_transform_properties(ui_context_initializer):
    workflow = Layer("Layer").workflows[0]
    provider = TransformPropertyProvider()

    assert provider.can_handle([workflow]) is False


@pytest.mark.ui
def test_step_has_no_transform_properties(ui_context_initializer):
    step = Step(typelabel="Contour")
    provider = TransformPropertyProvider()

    assert provider.can_handle([step]) is False
