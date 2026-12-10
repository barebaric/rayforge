# flake8: noqa: E402
"""Tests for the Run order row of the import dialog."""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

import pytest
from gi.repository import Gtk

from rayforge.context import get_context
from rayforge.core.import_spec import ImportSpec, LayerImportMode, RunOrder
from rayforge.core.vectorization_spec import PassthroughSpec
from rayforge.doceditor.editor import DocEditor
from rayforge.image.svg.importer import SvgImporter
from rayforge.ui_gtk.doceditor.import_dialog import ImportDialog

FEATURES = SvgImporter.features

SVG = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<svg xmlns="http://www.w3.org/2000/svg" '
    'width="100mm" height="100mm" viewBox="0 0 100 100">'
    '<g id="g1"><rect x="0" y="0" width="10" height="10"/></g>'
    '<g id="g2"><rect x="90" y="90" width="10" height="10"/></g>'
    "</svg>"
)

#: The Workflow row's first entry: a workflow the import builds.
NEW_WORKFLOW = 0


@pytest.fixture
def editor(ui_context_initializer, ui_task_mgr):
    editor = DocEditor(
        task_manager=ui_task_mgr, context=ui_context_initializer
    )
    yield editor
    editor.cleanup()


def _make_dialog(editor, tmp_path) -> ImportDialog:
    path = tmp_path / "layers.svg"
    path.write_text(SVG, encoding="utf-8")
    return ImportDialog(Gtk.Window(), editor, path, "image/svg+xml", FEATURES)


def _spec(dialog) -> ImportSpec:
    spec = dialog._get_current_spec()
    assert isinstance(spec.vectorization, PassthroughSpec)
    return spec


@pytest.mark.ui
def test_a_new_workflow_is_the_default(editor, tmp_path):
    dialog = _make_dialog(editor, tmp_path)

    assert dialog.workflow_row.get_selected() == NEW_WORKFLOW
    assert dialog.run_order_row.get_visible()
    assert dialog._get_run_order() is RunOrder.LAYER_BY_LAYER
    dialog.destroy()


@pytest.mark.ui
def test_the_run_order_row_hides_for_an_existing_workflow(editor, tmp_path):
    """An existing workflow already runs in its own order."""
    dialog = _make_dialog(editor, tmp_path)
    dialog.editor.workflow.create_for_source_layer(
        dialog.editor.doc.setups[0], None, []
    )
    dialog._populate_workflow_row()

    dialog.workflow_row.set_selected(1)

    # The row hides because the chosen workflow runs in its own order.
    assert not dialog.run_order_row.get_visible()
    assert _spec(dialog).layer_import_mode is LayerImportMode.MAP_TO_EXISTING
    dialog.destroy()


@pytest.mark.ui
def test_part_by_part_becomes_the_remembered_preference(editor, tmp_path):
    """The choice is a user preference, not document state."""
    dialog = _make_dialog(editor, tmp_path)

    dialog.run_order_row.set_selected(1)
    assert dialog._get_run_order() is RunOrder.PART_BY_PART
    assert get_context().config.import_run_order is RunOrder.PART_BY_PART

    dialog.run_order_row.set_selected(0)
    assert dialog._get_run_order() is RunOrder.LAYER_BY_LAYER
    assert get_context().config.import_run_order is RunOrder.LAYER_BY_LAYER
    dialog.destroy()


@pytest.mark.ui
def test_the_remembered_preference_is_restored_on_open(editor, tmp_path):
    get_context().config.set_import_run_order(RunOrder.PART_BY_PART)

    dialog = _make_dialog(editor, tmp_path)

    assert dialog.run_order_row.get_selected() == 1
    assert dialog._get_run_order() is RunOrder.PART_BY_PART
    dialog.destroy()
