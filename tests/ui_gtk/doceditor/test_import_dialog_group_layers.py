# flake8: noqa: E402
import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

import pytest
from gi.repository import Gtk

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


@pytest.mark.ui
def test_group_switch_is_off_by_default(editor, tmp_path):
    dialog = _make_dialog(editor, tmp_path)

    assert dialog.group_import_switch.get_active() is False
    spec = dialog._get_current_spec()
    assert isinstance(spec, PassthroughSpec)
    assert spec.group_imported_layers is False
    dialog.destroy()


@pytest.mark.ui
def test_spec_carries_group_state(editor, tmp_path):
    dialog = _make_dialog(editor, tmp_path)

    dialog.group_import_switch.set_active(True)
    spec = dialog._get_current_spec()
    assert isinstance(spec, PassthroughSpec)
    assert spec.group_imported_layers is True
    dialog.destroy()


@pytest.mark.ui
def test_group_switch_disabled_for_flatten(editor, tmp_path):
    dialog = _make_dialog(editor, tmp_path)

    dialog.layer_import_mode_row.set_selected(3)
    assert not dialog.group_import_switch.get_sensitive()

    dialog.group_import_switch.set_active(True)
    spec = dialog._get_current_spec()
    assert isinstance(spec, PassthroughSpec)
    assert spec.group_imported_layers is False

    dialog.layer_import_mode_row.set_selected(1)
    assert dialog.group_import_switch.get_sensitive()
    dialog.destroy()


@pytest.mark.ui
def test_spec_applies_group_state_to_switch(editor, tmp_path):
    dialog = _make_dialog(editor, tmp_path)

    dialog._apply_spec_to_widgets(PassthroughSpec(group_imported_layers=True))

    assert dialog.group_import_switch.get_active() is True
    dialog.destroy()
