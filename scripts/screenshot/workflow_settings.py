"""Screenshot: workflow settings dialog."""

import logging

from utils import (
    load_project,
    restore_config,
    run_on_main_thread,
    take_screenshot,
    wait_for_settled,
    wait_for_widget_mapped,
)

from rayforge.core.workflow import Workflow
from rayforge.ui_gtk.doceditor.workflow_settings_dialog import (
    WorkflowSettingsDialog,
)
from rayforge.uiscript import app, win

logger = logging.getLogger(__name__)


def _open_workflow_settings() -> tuple[WorkflowSettingsDialog, Workflow]:
    doc = win.doc_editor.doc
    workflow = next(
        (item for item in doc.workflows if item.steps),
        doc.workflows[0],
    )
    dialog = win.sidebar.open_workflow_settings(workflow)
    return dialog, workflow


@restore_config
def main():
    load_project(win, "contour.ryp")
    if not wait_for_settled(win, timeout=30):
        logger.error("Document did not settle in time")
        app.quit_idle()
        return

    dialog, workflow = run_on_main_thread(_open_workflow_settings)
    logger.info("Opened workflow settings for '%s'", workflow.name)
    if not wait_for_widget_mapped(dialog, timeout=10):
        logger.error("Workflow settings dialog did not map in time")
        app.quit_idle()
        return

    take_screenshot()
    app.quit_idle()


main()
