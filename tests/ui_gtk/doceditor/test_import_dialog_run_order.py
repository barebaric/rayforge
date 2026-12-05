# flake8: noqa: E402
"""Tests for the Workflows and Run order rows of the import dialog."""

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

ONE_WORKFLOW = 0
MATCH_EXISTING = 1
PER_LAYER = 2
FLATTEN = 3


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
def test_one_workflow_is_the_default(editor, tmp_path):
    dialog = _make_dialog(editor, tmp_path)

    assert dialog.layer_import_mode_row.get_selected() == ONE_WORKFLOW
    assert _spec(dialog).run_order is RunOrder.LAYER_BY_LAYER
    dialog.destroy()


@pytest.mark.ui
def test_the_run_order_row_shows_only_for_one_workflow(editor, tmp_path):
    dialog = _make_dialog(editor, tmp_path)

    assert dialog.run_order_row.get_visible()

    for index in (MATCH_EXISTING, PER_LAYER, FLATTEN):
        dialog.layer_import_mode_row.set_selected(index)
        assert not dialog.run_order_row.get_visible(), index

    dialog.layer_import_mode_row.set_selected(ONE_WORKFLOW)
    assert dialog.run_order_row.get_visible()
    dialog.destroy()


@pytest.mark.ui
def test_per_layer_asks_for_no_run_order(editor, tmp_path):
    dialog = _make_dialog(editor, tmp_path)

    dialog.layer_import_mode_row.set_selected(PER_LAYER)
    spec = _spec(dialog)

    assert spec.run_order is None
    assert spec.layer_import_mode is LayerImportMode.NEW_WORKFLOWS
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

    assert dialog.layer_import_mode_row.get_selected() == ONE_WORKFLOW
    assert dialog.run_order_row.get_selected() == 1
    dialog.destroy()


@pytest.mark.ui
def test_a_spec_without_a_run_order_shows_the_old_modes(editor, tmp_path):
    dialog = _make_dialog(editor, tmp_path)

    dialog._apply_spec_to_widgets(
        PassthroughSpec(layer_import_mode=LayerImportMode.FLATTEN)
    )
    assert dialog.layer_import_mode_row.get_selected() == FLATTEN

    dialog._apply_spec_to_widgets(
        PassthroughSpec(layer_import_mode=LayerImportMode.MAP_TO_EXISTING)
    )
    assert dialog.layer_import_mode_row.get_selected() == MATCH_EXISTING

    dialog._apply_spec_to_widgets(
        PassthroughSpec(layer_import_mode=LayerImportMode.NEW_WORKFLOWS)
    )
    assert dialog.layer_import_mode_row.get_selected() == PER_LAYER
    dialog.destroy()
