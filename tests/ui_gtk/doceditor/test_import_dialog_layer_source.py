# flake8: noqa: E402
import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from pathlib import Path

import pytest
import yaml
from gi.repository import Gtk

from rayforge import config as config_module
from rayforge.core.import_spec import ImportSpec, LayerImportMode
from rayforge.core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
)
from rayforge.doceditor.editor import DocEditor
from rayforge.image.dxf.importer import DxfImporter
from rayforge.image.svg.importer import SvgImporter
from rayforge.ui_gtk.doceditor.import_dialog import ImportDialog

FEATURES = SvgImporter.features

# An SVG with distinct stroke colors but no layer structure: this is
# the shape of file that makes the dialog default to color grouping.
SVG = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<svg xmlns="http://www.w3.org/2000/svg" '
    'width="100mm" height="50mm" viewBox="0 0 100 50">'
    '<path d="M 10,10 L 40,10" stroke="#ff0000" fill="none" '
    'stroke-width="2"/>'
    '<path d="M 10,30 L 40,30" stroke="#0000ff" fill="none" '
    'stroke-width="2"/>'
    "</svg>"
)


@pytest.fixture
def editor(ui_context_initializer, ui_task_mgr):
    editor = DocEditor(
        task_manager=ui_task_mgr, context=ui_context_initializer
    )
    yield editor
    editor.cleanup()


def _make_dialog(editor, tmp_path) -> ImportDialog:
    path = tmp_path / "colors.svg"
    path.write_text(SVG, encoding="utf-8")
    return ImportDialog(
        Gtk.Window(),
        editor,
        path,
        "image/svg+xml",
        FEATURES,
        layer_sources=SvgImporter.layer_sources,
    )


def _selected_source(dialog: ImportDialog) -> LayerSource:
    choices = dialog._layer_source_choices()
    return choices[dialog.layer_source_row.get_selected()]


@pytest.mark.ui
def test_defaults_to_colors_without_preference(editor, tmp_path):
    dialog = _make_dialog(editor, tmp_path)

    assert _selected_source(dialog) == LayerSource.COLORS
    dialog.destroy()


@pytest.mark.ui
def test_remembered_choice_wins_over_heuristic(
    editor, ui_context_initializer, tmp_path
):
    ui_context_initializer.config.set_import_layer_source(LayerSource.LAYERS)
    dialog = _make_dialog(editor, tmp_path)

    assert _selected_source(dialog) == LayerSource.LAYERS
    dialog.destroy()


@pytest.mark.ui
def test_remembered_colors_choice_is_kept(
    editor, ui_context_initializer, tmp_path
):
    ui_context_initializer.config.set_import_layer_source(LayerSource.COLORS)
    dialog = _make_dialog(editor, tmp_path)

    assert _selected_source(dialog) == LayerSource.COLORS
    dialog.destroy()


@pytest.mark.ui
def test_user_choice_is_remembered(editor, ui_context_initializer, tmp_path):
    dialog = _make_dialog(editor, tmp_path)
    assert _selected_source(dialog) == LayerSource.COLORS

    choices = dialog._layer_source_choices()
    dialog.layer_source_row.set_selected(choices.index(LayerSource.LAYERS))

    assert ui_context_initializer.config.import_layer_source == (
        LayerSource.LAYERS
    )
    dialog.destroy()


@pytest.mark.ui
def test_user_choice_is_persisted_to_disk(
    editor, ui_context_initializer, tmp_path
):
    dialog = _make_dialog(editor, tmp_path)
    choices = dialog._layer_source_choices()
    dialog.layer_source_row.set_selected(choices.index(LayerSource.FLAT))
    dialog.destroy()

    data = yaml.safe_load(config_module.CONFIG_FILE.read_text())
    assert data["import_layer_source"] == "flat"


@pytest.mark.ui
def test_reimport_spec_does_not_change_remembered_choice(
    editor, ui_context_initializer, tmp_path
):
    dialog = _make_dialog(editor, tmp_path)
    spec = ImportSpec(PassthroughSpec(layer_source=LayerSource.LAYERS))

    dialog._apply_spec_to_widgets(spec)

    assert _selected_source(dialog) == LayerSource.LAYERS
    assert ui_context_initializer.config.import_layer_source is None
    dialog.destroy()


def _make_dialog_for(editor, tmp_path, name, data, mime, cls):
    path = tmp_path / name
    path.write_bytes(data)
    return ImportDialog(
        Gtk.Window(),
        editor,
        path,
        mime,
        cls.features,
        layer_sources=cls.layer_sources,
    )


@pytest.mark.ui
def test_a_single_layer_is_still_listed(editor, tmp_path):
    """One layer is a layer: it is shown like any other, not hidden."""
    data = (
        Path(__file__).parent.parent.parent / "image" / "dxf" / "circle.dxf"
    ).read_bytes()
    dialog = _make_dialog_for(
        editor,
        tmp_path,
        "circle.dxf",
        data,
        "image/vnd.dxf",
        DxfImporter,
    )

    assert dialog.layers_group.get_visible()
    assert len(dialog._layer_widgets) == 1
    dialog.destroy()


@pytest.mark.ui
def test_the_last_layer_cannot_be_switched_off(editor, tmp_path):
    """An import with no layers selected would import nothing."""
    dialog = _make_dialog(editor, tmp_path)

    switches = list(dialog._layer_widgets)
    assert len(switches) >= 2

    # Turn them all off; the last one is refused and stays on.
    for switch in switches:
        switch.set_active(False)

    assert [s.get_active() for s in switches].count(True) == 1
    active = dialog._get_active_layer_ids()
    assert active is not None and len(active) == 1
    dialog.destroy()


@pytest.mark.ui
def test_the_workflow_row_has_a_group_of_its_own(editor, tmp_path):
    """Where parts go is a document question, not a layer one."""
    dialog = _make_dialog(editor, tmp_path)

    # A PreferencesGroup parents through an internal ListBox, so the
    # owning group is found by walking back up.
    parent = dialog.workflow_row.get_parent()
    while parent is not None and parent is not dialog.workflows_group:
        assert parent is not dialog.layers_group
        parent = parent.get_parent()
    assert parent is dialog.workflows_group
    dialog.destroy()


@pytest.mark.ui
def test_new_workflow_is_the_default(editor, tmp_path):
    dialog = _make_dialog(editor, tmp_path)

    spec = dialog._get_current_spec()
    assert isinstance(spec.vectorization, PassthroughSpec)
    assert spec.target_workflow_uid is None
    assert spec.layer_import_mode == LayerImportMode.NEW_WORKFLOWS
    dialog.destroy()
