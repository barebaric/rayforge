"""UI tests for the workflow settings dialog."""

import pytest

from rayforge.core.doc import Doc
from rayforge.core.step import Step
from rayforge.core.workflow import WorkflowByPart
from rayforge.doceditor.editor import DocEditor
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
    assert [cls.TYPELABEL for cls in dialog._workflow_types] == [
        "Step by Step",
        "Part by Part",
    ]
    assert dialog.color_row.color == "#123456"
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

    dialog.color_row.choose_color("#abcdef")
    assert workflow.color == "#abcdef"

    dialog.enabled_row.set_active(False)
    assert workflow.enabled is False
    dialog.destroy()


@pytest.mark.ui
def test_converting_rebinds_the_whole_dialog(
    ui_context_initializer, ui_task_mgr
):
    """The dialog follows the workflow that replaces the converted one."""
    editor = DocEditor(
        task_manager=ui_task_mgr, context=ui_context_initializer
    )
    workflow = editor.doc.workflows[0]
    workflow.add_step(Step(typelabel="Contour", name="S"))
    dialog = WorkflowSettingsDialog(
        workflow=workflow, transient_for=None, editor=editor
    )

    dialog._apply_workflow_type(WorkflowByPart)

    assert isinstance(editor.doc.workflows[0], WorkflowByPart)
    assert dialog.workflow is editor.doc.workflows[0]
    assert dialog.workflow.parent is editor.doc
    assert dialog.step_list is not None
    assert dialog.step_list.workflow is dialog.workflow
    assert dialog.post_processor_group.workflow is dialog.workflow

    dialog.destroy()
    editor.cleanup()
