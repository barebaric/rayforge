"""UI tests for the workflow settings dialog."""

import pytest
from gi.repository import Gdk

from rayforge.core.doc import Doc
from rayforge.ui_gtk.doceditor.workflow_settings_dialog import (
    WorkflowSettingsDialog,
)


def _make_dialog(color: str | None = None):
    workflow = Doc().workflows[0]
    if color is not None:
        workflow.set_color(color)
    dialog = WorkflowSettingsDialog(
        workflow=workflow, transient_for=None, editor=None
    )
    return dialog, workflow


@pytest.mark.ui
def test_shows_workflow_name_color_and_enabled(ui_context_initializer):
    dialog, workflow = _make_dialog("#123456")

    assert dialog.name_row.get_text() == workflow.name
    assert dialog.setup_row.get_selected() == 0
    rgba = dialog.color_row._button.get_rgba()
    assert (
        round(rgba.red * 255),
        round(rgba.green * 255),
        round(rgba.blue * 255),
    ) == (0x12, 0x34, 0x56)
    assert dialog.enabled_row.get_active() == workflow.enabled
    assert dialog.delete_button.get_label() == "Delete"
    assert dialog.stack.get_visible_child_name() == "workflow"
    assert dialog.btn_workflow.get_active()
    assert dialog.tab_switcher.button("post-processing") is not None
    assert dialog.empty_steps_box.get_visible()

    dialog.btn_post_processing.set_active(True)
    assert dialog.stack.get_visible_child_name() == "post-processing"

    dialog.destroy()


@pytest.mark.ui
def test_edits_name_color_and_enabled(ui_context_initializer):
    dialog, workflow = _make_dialog()

    dialog.name_row.set_text("New name")
    assert workflow.name == "New name"

    rgba = Gdk.RGBA()
    rgba.parse("#abcdef")
    dialog.color_row._button.set_rgba(rgba)
    assert workflow.color == "#abcdef"

    dialog.enabled_row.set_active(False)
    assert workflow.enabled is False
    dialog.destroy()
