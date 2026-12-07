# flake8: noqa: E402
"""Tests for the Run order row of the import dialog."""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

import pytest
from gi.repository import Gtk

from rayforge.core.vectorization_spec import (
    LayerImportMode,
    PassthroughSpec,
    RunOrder,
)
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


def _spec(dialog) -> PassthroughSpec:
    spec = dialog._get_current_spec()
    assert isinstance(spec, PassthroughSpec)
    return spec


@pytest.mark.ui
def test_a_new_workflow_is_the_default(editor, tmp_path):
    dialog = _make_dialog(editor, tmp_path)

    assert dialog.workflow_row.get_selected() == NEW_WORKFLOW
    assert dialog.run_order_row.get_visible()
    assert _spec(dialog).run_order is RunOrder.LAYER_BY_LAYER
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

    # The row hides because the chosen workflow runs in its own order;
    # the spec still records the row's state, which is the default.
    assert not dialog.run_order_row.get_visible()
    assert _spec(dialog).run_order is RunOrder.LAYER_BY_LAYER
    assert _spec(dialog).layer_import_mode is LayerImportMode.MAP_TO_EXISTING
    dialog.destroy()


@pytest.mark.ui
def test_part_by_part_is_carried_in_the_spec(editor, tmp_path):
    dialog = _make_dialog(editor, tmp_path)

    dialog.run_order_row.set_selected(1)
    assert _spec(dialog).run_order is RunOrder.PART_BY_PART

    dialog.run_order_row.set_selected(0)
    assert _spec(dialog).run_order is RunOrder.LAYER_BY_LAYER
    dialog.destroy()


@pytest.mark.ui
def test_the_run_order_comes_back_from_the_spec(editor, tmp_path):
    dialog = _make_dialog(editor, tmp_path)

    dialog._apply_spec_to_widgets(
        PassthroughSpec(run_order=RunOrder.PART_BY_PART)
    )

    assert dialog.workflow_row.get_selected() == NEW_WORKFLOW
    assert dialog.run_order_row.get_selected() == 1
    assert dialog.run_order_row.get_visible()
    dialog.destroy()


@pytest.mark.ui
def test_a_spec_from_an_older_document_shows_the_default_order(
    editor, tmp_path
):
    """A spec recorded before the row existed reads as the default.

    There is no "no run order" any more: an import always builds one
    workflow, so a document without the field gets step by step.
    """
    dialog = _make_dialog(editor, tmp_path)

    dialog._apply_spec_to_widgets(PassthroughSpec())

    assert dialog.run_order_row.get_visible()
    assert dialog.run_order_row.get_selected() == 0
    assert _spec(dialog).run_order is RunOrder.LAYER_BY_LAYER
    dialog.destroy()
