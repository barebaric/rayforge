# flake8: noqa: E402
import asyncio
import logging
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from rayforge.context import get_context
from rayforge.core.color import ColorSet
from rayforge.core.layer import Layer
from rayforge.core.step import Step
from rayforge.core.workpiece import WorkPiece
from rayforge.machine.models.machine import Machine

# Platform-Specific Setup
if sys.platform.startswith("linux"):
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    if not os.environ.get("DISPLAY"):
        pytest.skip(
            "DISPLAY not set on Linux, skipping UI tests. Run with xvfb-run.",
            allow_module_level=True,
        )


# Gtk imports must happen AFTER the platform setup and display check.
import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("Gdk", "4.0")
from gi.repository import Adw, Gdk, GLib, Gtk

from rayforge.ui_gtk.canvas2d.elements.workpiece import WorkPieceElement
from rayforge.ui_gtk.doceditor.property_providers.transform import (
    TransformPropertyProvider,
)
from rayforge.ui_gtk.doceditor.property_providers.workflow import (
    WorkflowPropertyProvider,
)
from rayforge.ui_gtk.mainwindow import MainWindow

logger = logging.getLogger(__name__)


def _find_entry(widget):
    """Finds the inline rename entry inside a row."""
    if isinstance(widget, Gtk.Entry):
        return widget
    child = widget.get_first_child()
    while child:
        found = _find_entry(child)
        if found is not None:
            return found
        child = child.get_next_sibling()
    return None


# Helper functions adapted for robust testing


def process_events_for_duration(duration_sec: float):
    """
    Processes all pending GTK events for a given duration without blocking.
    """
    end_time = time.monotonic() + duration_sec
    context = GLib.main_context_default()
    while time.monotonic() < end_time:
        while context.pending():
            context.iteration(False)
        time.sleep(0.01)


def wait_for_document_to_settle(window: MainWindow, timeout: int = 45) -> bool:
    """
    Waits for the 'document_settled' signal in a thread-safe manner.
    """
    settled_event = threading.Event()

    def on_settled(sender):
        logger.info("Received 'document_settled' signal.")
        settled_event.set()

    handler_id = window.doc_editor.document_settled.connect(on_settled)

    logger.info("Waiting for document to settle...")
    start_time = time.monotonic()

    while not settled_event.is_set():
        process_events_for_duration(0.1)
        if time.monotonic() - start_time > timeout:
            logger.error("Timeout waiting for document_settled signal.")
            window.doc_editor.document_settled.disconnect(handler_id)
            return False

    window.doc_editor.document_settled.disconnect(handler_id)
    return window.doc_editor.doc.has_result()


@pytest.fixture
def assets_path() -> Path:
    return Path(__file__).parent.parent


@pytest.fixture
def test_file_path(assets_path: Path) -> Path:
    path = assets_path / "image" / "png" / "color.png"
    assert path.exists()
    return path


def _find_button(widget, label: str):
    if isinstance(widget, Gtk.Button) and widget.get_label() == label:
        return widget
    child = widget.get_first_child()
    while child is not None:
        found = _find_button(child, label)
        if found is not None:
            return found
        child = child.get_next_sibling()
    return None


@pytest.fixture
def app_and_window(ui_context_initializer, request):
    """Sets up the Adw.Application and MainWindow without blocking."""
    from rayforge.ui_gtk import sim3d

    sim3d.initialize()
    assert sim3d.initialized, "Canvas3D failed to initialize"

    win = None

    class TestApp(Adw.Application):
        def do_activate(self):
            nonlocal win
            win = MainWindow(application=self)
            win.set_default_size(1280, 800)
            self.win = win

    test_name = request.node.name.replace("_", "-")
    app_id = f"org.rayforge.rayforge.test.{test_name}"
    app = TestApp(application_id=app_id)
    app.register(None)
    app.activate()
    process_events_for_duration(0.5)

    assert hasattr(app, "win") and app.win is not None
    win = app.win
    win.present()
    process_events_for_duration(0.5)

    yield app, win

    # Teardown
    if win:
        win.doc_editor.cleanup()
        win.close()
        app.quit()
    process_events_for_duration(0.2)


@pytest.mark.ui
def test_rename_focuses_inline_name_entry(app_and_window, assets_path):
    """F2 rename edits the selected item's name inline in the sidebar."""
    _app, win = app_and_window
    project = assets_path / "doceditor" / "assets" / "workpieces_project.ryp"
    assert win.doc_editor.file.load_project_from_path(project)
    process_events_for_duration(0.5)

    wp = next(iter(win.doc_editor.doc.get_descendants(of_type=WorkPiece)))
    win.surface.select_items([wp])
    process_events_for_duration(0.2)
    win.on_menu_rename(None, None)
    process_events_for_duration(0.2)

    row = win.sidebar.parts_tree.find_row(wp.uid)
    assert row is not None
    entry = _find_entry(row)
    assert entry is not None
    assert entry.get_text() == wp.name


@pytest.mark.ui
def test_sidebar_shows_only_the_active_layer_parts(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    first = WorkPiece("Sidebar A")
    doc.active_layer.add_child(first)

    second_layer = Layer("Second")
    doc.add_layer(second_layer)
    second = WorkPiece("Sidebar B")
    second_layer.add_child(second)
    process_events_for_duration(0.3)

    assert win.sidebar.get_visible()
    assert win.sidebar.parts_tree.find_row(first.uid) is not None
    assert win.sidebar.parts_tree.find_row(second.uid) is None

    win.doc_editor.layer.set_active_layer(second_layer)
    process_events_for_duration(0.3)
    assert win.sidebar.parts_tree.find_row(first.uid) is None
    assert win.sidebar.parts_tree.find_row(second.uid) is not None


@pytest.mark.ui
def test_sidebar_shows_parts_and_operations_together(app_and_window):
    _app, win = app_and_window
    assert win.sidebar.parts_tree.get_visible()
    assert win.sidebar.operations_tree.get_visible()


@pytest.mark.ui
def test_parts_pane_folds_and_restores(app_and_window):
    _app, win = app_and_window
    sidebar = win.sidebar
    config = get_context().config
    process_events_for_duration(0.3)
    expanded_position = sidebar._split.get_position()

    sidebar.set_parts_pane_visible(False)
    process_events_for_duration(0.3)

    assert not sidebar.parts_tree.get_visible()
    assert config.sidebar_parts_visible is False
    assert sidebar._split.get_position() <= (
        sidebar._parts_header_height() + 2
    )

    sidebar.set_parts_pane_visible(True)
    process_events_for_duration(0.3)

    assert sidebar.parts_tree.get_visible()
    assert config.sidebar_parts_visible is True
    assert sidebar._split.get_position() == pytest.approx(
        expanded_position, abs=2
    )


@pytest.mark.ui
def test_parts_pane_height_is_persisted(app_and_window):
    _app, win = app_and_window
    sidebar = win.sidebar
    config = get_context().config
    process_events_for_duration(0.3)

    sidebar._split.set_position(260)
    process_events_for_duration(0.6)

    assert config.sidebar_parts_height == sidebar._split.get_position()


@pytest.mark.ui
def test_drop_part_on_scoped_workflow_assigns_it(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    layer = doc.active_layer
    workflow = layer.workflows[0]
    part_a = WorkPiece("Part A")
    part_b = WorkPiece("Part B")
    layer.add_child(part_a)
    layer.add_child(part_b)
    win.doc_editor.workflow.set_workflow_workpieces(workflow, [part_a.uid])
    process_events_for_duration(0.3)

    part_row = win.sidebar.parts_tree.find_row(part_b.uid)
    workflow_row = win.sidebar.operations_tree.find_row(workflow.uid)
    assert part_row is not None and workflow_row is not None

    dropped = win.sidebar.operations_tree._on_workpiece_workflow_drop(
        None, part_row, 0, 0, workflow_row
    )

    assert dropped is True
    assert workflow.workpiece_uids == [part_a.uid, part_b.uid]

    win.doc_editor.history_manager.undo()
    assert workflow.workpiece_uids == [part_a.uid]


@pytest.mark.ui
def test_drop_part_on_empty_workflow_assigns_it(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    layer = doc.active_layer
    workflow = layer.workflows[0]
    part = WorkPiece("Part")
    layer.add_child(part)
    workflow.set_workpiece_uids([])
    process_events_for_duration(0.3)

    part_row = win.sidebar.parts_tree.find_row(part.uid)
    workflow_row = win.sidebar.operations_tree.find_row(workflow.uid)
    assert part_row is not None and workflow_row is not None

    dropped = win.sidebar.operations_tree._on_workpiece_workflow_drop(
        None, part_row, 0, 0, workflow_row
    )

    assert dropped is True
    assert workflow.workpiece_uids == [part.uid]


@pytest.mark.ui
def test_drop_duplicate_part_on_workflow_is_noop(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    layer = doc.active_layer
    workflow = layer.workflows[0]
    part = WorkPiece("Part")
    layer.add_child(part)
    win.doc_editor.workflow.set_workflow_workpieces(
        workflow, [part.uid], coalesce=False
    )
    process_events_for_duration(0.3)

    part_row = win.sidebar.parts_tree.find_row(part.uid)
    workflow_row = win.sidebar.operations_tree.find_row(workflow.uid)
    assert part_row is not None and workflow_row is not None

    dropped = win.sidebar.operations_tree._on_workpiece_workflow_drop(
        None, part_row, 0, 0, workflow_row
    )

    assert dropped is False
    assert workflow.workpiece_uids == [part.uid]


@pytest.mark.ui
def test_delete_on_operations_part_removes_step_assignment(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    layer = doc.active_layer
    workflow = layer.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    workflow.add_step(step)
    part = WorkPiece("Part")
    layer.add_child(part)
    win.doc_editor.workflow.set_workflow_workpieces(
        workflow, [part.uid], coalesce=False
    )
    win.doc_editor.step.set_step_workpieces(step, [part.uid])
    win.sidebar.operations_tree.expand(workflow.uid)
    win.sidebar.operations_tree.expand(step.uid)
    process_events_for_duration(0.3)

    part_row = win.sidebar.operations_tree.find_row(part.uid)
    assert part_row is not None and part_row.step is step
    win.sidebar.operations_tree.on_row_activated(part_row.spec)
    win.on_menu_remove(None, None)

    assert part in layer.children
    assert workflow.workpiece_uids == [part.uid]
    assert step.workpiece_uids == []

    win.doc_editor.history_manager.undo()
    assert step.workpiece_uids == [part.uid]


@pytest.mark.ui
def test_part_drag_motion_over_workflow_does_not_crash(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    layer = doc.active_layer
    workflow = layer.workflows[0]
    part = WorkPiece("Part")
    layer.add_child(part)
    workflow.set_workpiece_uids([part.uid])
    process_events_for_duration(0.3)

    row = win.sidebar.operations_tree.find_row(workflow.uid)
    assert row is not None
    try:
        action = win.sidebar.operations_tree._on_workpiece_motion(
            None, 0, 1, row
        )
        assert action == Gdk.DragAction.COPY
        assert row.has_css_class("drop-into")
    finally:
        win.sidebar.operations_tree.clear_drop_markers()


@pytest.mark.ui
def test_drop_part_on_step_assigns_workflow_and_step(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    layer = doc.active_layer
    workflow = layer.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    workflow.add_step(step)
    part_a = WorkPiece("Part A")
    part_b = WorkPiece("Part B")
    layer.add_child(part_a)
    layer.add_child(part_b)
    win.doc_editor.workflow.set_workflow_workpieces(workflow, [part_a.uid])
    win.doc_editor.step.set_step_workpieces(step, [part_a.uid])
    process_events_for_duration(0.3)

    part_row = win.sidebar.parts_tree.find_row(part_b.uid)
    step_row = win.sidebar.operations_tree.find_row(step.uid)
    assert part_row is not None and step_row is not None

    dropped = win.sidebar.operations_tree._on_workpiece_step_drop(
        None, part_row, 0, 0, step_row
    )

    assert dropped is True
    assert workflow.workpiece_uids == [part_a.uid, part_b.uid]
    assert step.workpiece_uids == [part_a.uid, part_b.uid]

    win.doc_editor.history_manager.undo()
    assert workflow.workpiece_uids == [part_a.uid]
    assert step.workpiece_uids == [part_a.uid]


@pytest.mark.ui
def test_drop_part_on_workflow_in_other_layer_is_rejected(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    first_layer = doc.active_layer
    part = WorkPiece("Part")
    first_layer.add_child(part)

    second_layer = Layer("Second")
    doc.add_layer(second_layer)
    target_workflow = second_layer.workflows[0]
    target_workflow.set_workpiece_uids([])
    win.doc_editor.layer.set_active_layer(first_layer)
    process_events_for_duration(0.3)

    part_row = win.sidebar.parts_tree.find_row(part.uid)
    workflow_row = win.sidebar.operations_tree.find_row(target_workflow.uid)
    assert part_row is not None and workflow_row is not None

    dropped = win.sidebar.operations_tree._on_workpiece_workflow_drop(
        None, part_row, 0, 0, workflow_row
    )

    assert dropped is False
    assert target_workflow.workpiece_uids == []


@pytest.mark.ui
def test_sidebar_selection_drives_the_canvas_selection(app_and_window):
    _app, win = app_and_window
    wp = WorkPiece("Pick me")
    win.doc_editor.doc.active_layer.add_child(wp)
    process_events_for_duration(0.2)

    win.sidebar.select_item(wp)
    process_events_for_duration(0.2)
    assert list(win.surface.get_selected_items()) == [wp]
    row = win.sidebar.parts_tree.find_row(wp.uid)
    assert row is not None and row.spec.selected

    win.surface.select_items([])
    process_events_for_duration(0.2)
    row = win.sidebar.parts_tree.find_row(wp.uid)
    assert row is not None and not row.spec.selected


@pytest.mark.ui
def test_toggle_sidebar_action_hides_and_restores_it(app_and_window):
    _app, win = app_and_window
    action = win.action_manager.get_action("toggle_sidebar")
    config = get_context().config
    assert win.sidebar.get_visible()

    action.change_state(GLib.Variant.new_boolean(False))
    process_events_for_duration(0.2)
    assert not win.sidebar.get_visible()
    assert config.sidebar_visible is False

    action.change_state(GLib.Variant.new_boolean(True))
    process_events_for_duration(0.2)
    assert win.sidebar.get_visible()
    assert config.sidebar_visible is True


@pytest.mark.ui
def test_part_visibility_hides_the_canvas_element(app_and_window):
    _app, win = app_and_window
    wp = WorkPiece("Hidden part")
    win.doc_editor.doc.active_layer.add_child(wp)
    process_events_for_duration(0.2)
    element = next(
        elem
        for elem in win.surface.find_by_type(WorkPieceElement)
        if elem.data is wp
    )
    row = win.sidebar.parts_tree.find_row(wp.uid)
    assert element.visible and row is not None

    win.sidebar.parts_tree.on_eye_toggled(row.spec)
    process_events_for_duration(0.3)

    assert wp.visible is False
    assert element.visible is False


@pytest.mark.ui
def test_layer_dropdown_shows_the_setup_and_part_count(app_and_window):
    _app, win = app_and_window
    layer = win.doc_editor.doc.active_layer
    layer.add_child(WorkPiece("One"))
    layer.add_child(WorkPiece("Two"))
    process_events_for_duration(0.3)

    dropdown = win.sidebar._layer_dropdown
    assert dropdown is not None
    subtitle = dropdown.subtitle_at(0)
    assert "Flat" in subtitle
    assert "2 parts" in subtitle
    assert win.doc_editor.context.machine.active_wcs in subtitle

    layer.set_wcs("G55")
    layer.set_rotary_enabled(True)
    process_events_for_duration(0.3)

    dropdown = win.sidebar._layer_dropdown
    assert dropdown is not None
    subtitle = dropdown.subtitle_at(0)
    assert "Rotary" in subtitle
    assert "G55" in subtitle
    assert "2 parts" in subtitle


@pytest.mark.ui
def test_sidebar_uses_a_dropdown_for_many_layers(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    for index in range(4):
        doc.add_layer(Layer(f"Extra {index}"))
    process_events_for_duration(0.3)

    dropdown = win.sidebar._layer_dropdown
    assert dropdown is not None
    assert dropdown.get_model().get_n_items() == 5

    dropdown.set_selected(3)
    process_events_for_duration(0.2)
    assert doc.active_layer is doc.layers[3]


@pytest.mark.ui
def test_sidebar_opens_layer_settings(app_and_window):
    _app, win = app_and_window
    win.sidebar._layer_settings_button.emit("clicked")
    process_events_for_duration(0.2)

    dialog = win.sidebar._layer_settings_dialog
    assert dialog is not None
    assert dialog.layer is win.doc_editor.doc.active_layer

    win.sidebar._close_layer_settings()
    process_events_for_duration(0.1)
    assert win.sidebar._layer_settings_dialog is None


@pytest.mark.ui
def test_sidebar_layer_dropdown_switches_and_adds_layers(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    second = Layer("Second")
    doc.add_layer(second)
    process_events_for_duration(0.3)

    dropdown = win.sidebar._layer_dropdown
    assert dropdown is not None
    assert dropdown.get_model().get_n_items() == 2

    dropdown.set_selected(1)
    process_events_for_duration(0.2)
    assert doc.active_layer is second

    layer_count = len(doc.layers)
    win.sidebar._add_layer_button.emit("clicked")
    process_events_for_duration(0.2)
    assert len(doc.layers) == layer_count + 1


@pytest.mark.ui
def test_hidden_layer_is_marked_in_the_dropdown(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    second = Layer("Second")
    doc.add_layer(second)
    process_events_for_duration(0.3)

    win.doc_editor.layer.set_layer_visibility(second, False)
    process_events_for_duration(0.3)

    dropdown = win.sidebar._layer_dropdown
    assert dropdown is not None
    assert dropdown.label_at(1) == "Second (hidden)"


@pytest.mark.ui
def test_workflow_selection_shows_workflow_properties(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    layer = doc.active_layer
    workflow = layer.workflows[0]
    part = WorkPiece("Part")
    layer.add_child(part)
    process_events_for_duration(0.2)

    win.sidebar.select_item(workflow)
    process_events_for_duration(0.2)

    provider = next(
        p
        for p in win.item_props_widget.providers
        if isinstance(p, WorkflowPropertyProvider)
    )
    assert win.item_revealer.get_reveal_child()
    assert provider.steps_row.get_visible()
    assert win.item_props_widget._workflow_add_button.get_visible()
    assert provider._step_list is not None
    assert provider._step_list.workflow is workflow
    assert (
        win.item_props_widget._main_expander.title_label.get_text()
        == workflow.name
    )
    count = len(workflow.steps)
    expected = f"{count} step" if count == 1 else f"{count} steps"
    assert (
        win.item_props_widget._main_expander.subtitle_label.get_text()
        == expected
    )
    assert not win.item_props_widget._name_row.get_visible()


@pytest.mark.ui
def test_workflow_settings_open_from_the_tree(app_and_window):
    _app, win = app_and_window
    workflow = win.doc_editor.doc.active_layer.workflows[0]
    tree = win.sidebar.operations_tree

    tree.workflow_settings_requested.send(tree, workflow=workflow)
    process_events_for_duration(0.3)

    dialog = win.sidebar._workflow_settings_dialog
    assert dialog is not None
    assert dialog.workflow is workflow

    close_button = _find_button(dialog.get_content(), "Close")
    assert close_button is not None
    close_button.emit("clicked")
    process_events_for_duration(0.3)

    assert not dialog.get_visible()
    assert win.sidebar._workflow_settings_dialog is None

    tree.workflow_settings_requested.send(tree, workflow=workflow)
    process_events_for_duration(0.3)

    reopened = win.sidebar._workflow_settings_dialog
    assert reopened is not None
    assert reopened is not dialog
    assert reopened.get_visible()

    reopened.close()
    process_events_for_duration(0.3)
    assert win.sidebar._workflow_settings_dialog is None


@pytest.mark.ui
def test_layer_settings_reopen_after_being_closed(app_and_window):
    _app, win = app_and_window
    win.sidebar._layer_settings_button.emit("clicked")
    process_events_for_duration(0.2)

    first = win.sidebar._layer_settings_dialog
    assert first is not None
    close_button = _find_button(first.get_content(), "Close")
    assert close_button is not None
    close_button.emit("clicked")
    process_events_for_duration(0.3)

    assert win.sidebar._layer_settings_dialog is None

    win.sidebar._layer_settings_button.emit("clicked")
    process_events_for_duration(0.2)

    second = win.sidebar._layer_settings_dialog
    assert second is not None
    assert second is not first
    assert second.get_visible()

    second.close()
    process_events_for_duration(0.3)
    assert win.sidebar._layer_settings_dialog is None


@pytest.mark.ui
def test_workflow_color_change_refreshes_the_canvas_view(app_and_window):
    _app, win = app_and_window
    workflow = win.doc_editor.doc.active_layer.workflows[0]
    view_manager = win.surface.editor.view_manager
    assert view_manager.current_view_context is not None

    win.doc_editor.workflow.set_workflow_color(workflow, "#ff0000")
    process_events_for_duration(0.3)

    context = view_manager.current_view_context
    assert context is not None
    color_set = ColorSet.from_dict(context.layer_color_sets[workflow.uid])
    assert tuple(color_set.get_lut("cut")[-1][:3]) == pytest.approx(
        (1.0, 0.0, 0.0)
    )


@pytest.mark.ui
def test_step_delete_request_removes_the_step(app_and_window):
    _app, win = app_and_window
    workflow = win.doc_editor.doc.active_layer.workflows[0]
    step = Step(typelabel="Contour")
    workflow.add_step(step)
    process_events_for_duration(0.2)

    tree = win.sidebar.operations_tree
    tree.step_delete_requested.send(tree, step=step)
    process_events_for_duration(0.3)

    assert step not in workflow.steps

    win.doc_editor.history_manager.undo()
    assert step in workflow.steps


@pytest.mark.ui
def test_step_settings_open_from_the_tree(app_and_window):
    _app, win = app_and_window
    workflow = win.doc_editor.doc.active_layer.workflows[0]
    step = Step(typelabel="Contour")
    workflow.add_step(step)
    process_events_for_duration(0.2)

    from rayforge.ui_gtk.doceditor.step_settings.dialog import (
        StepSettingsDialog,
    )

    tree = win.sidebar.operations_tree
    tree.step_settings_requested.send(tree, step=step)
    process_events_for_duration(0.3)

    dialog = StepSettingsDialog._open_dialogs.get(id(step))
    assert dialog is not None
    assert dialog.step is step

    dialog.close()
    process_events_for_duration(0.2)
    assert id(step) not in StepSettingsDialog._open_dialogs


@pytest.mark.ui
def test_selecting_a_step_hides_transform_properties(app_and_window):
    _app, win = app_and_window
    workflow = win.doc_editor.doc.active_layer.workflows[0]
    step = Step(typelabel="Contour")
    workflow.add_step(step)
    process_events_for_duration(0.2)

    win.sidebar.select_item(step)
    process_events_for_duration(0.2)

    provider = next(
        p
        for p in win.item_props_widget.providers
        if isinstance(p, TransformPropertyProvider)
    )
    assert not any(widget.get_visible() for widget in provider._rows)
    assert win.item_revealer.get_reveal_child()


@pytest.mark.ui
def test_machine_settings_dialog_is_single_instance(app_and_window):
    """Machine settings opens as a single reusable dialog instance."""
    _app, win = app_and_window
    get_context().machine_mgr.create_default_machine()

    win.show_machine_settings(None, None)
    process_events_for_duration(0.3)
    assert win._machine_settings_dialog is not None
    first = win._machine_settings_dialog

    win.show_machine_settings(None, None)
    process_events_for_duration(0.3)
    assert win._machine_settings_dialog is first

    first.close()
    process_events_for_duration(0.3)
    assert win._machine_settings_dialog is None

    win.show_machine_settings(None, None)
    process_events_for_duration(0.3)
    assert win._machine_settings_dialog is not None
    assert win._machine_settings_dialog is not first


@pytest.mark.ui
def test_machine_settings_dialog_recreated_after_machine_switch(
    app_and_window,
):
    """Switching the active machine invalidates the open dialog."""
    _app, win = app_and_window
    mgr = get_context().machine_mgr
    machine_a = mgr.create_default_machine()
    get_context().config.set_machine(machine_a)

    win.show_machine_settings(None, None)
    process_events_for_duration(0.3)
    first = win._machine_settings_dialog
    assert first is not None
    assert first.machine is machine_a

    machine_b = mgr.create_default_machine()
    get_context().config.set_machine(machine_b)

    win.show_machine_settings(None, None)
    process_events_for_duration(0.3)
    assert win._machine_settings_dialog is not first
    assert win._machine_settings_dialog.machine is machine_b
    # The stale dialog for the old machine was closed automatically.
    assert not first.get_visible()

    # Closing the new dialog still resets the tracked reference.
    win._machine_settings_dialog.close()
    process_events_for_duration(0.3)
    assert win._machine_settings_dialog is None


def _enable_pointer_alignment(machine):
    from rayforge.machine.models.machine import Origin

    machine.set_axis_extents(400, 300)
    machine.set_origin(Origin.BOTTOM_LEFT)
    head = machine.get_default_laser_head()
    assert head is not None
    head.set_pointer_offset(10.0, 20.0)
    head.set_pointer_offset_enabled(True)
    machine.set_pointer_alignment(True)


@pytest.mark.ui
def test_click_to_move_shifted_with_alignment(app_and_window, mocker):
    """Click-to-move commands are shifted by -offset while pointer
    alignment is on, so the pointer dot lands on the clicked spot."""
    _app, win = app_and_window
    machine = get_context().config.machine
    assert machine is not None
    _enable_pointer_alignment(machine)
    machine.set_gcode_precision(2)

    move_to = mocker.patch.object(win.machine_cmd, "move_to")

    win._on_move_head_requested(None, x=100.126, y=50.124)

    move_to.assert_called_once()
    args = move_to.call_args.args
    assert args[0] is machine
    assert args[1] == pytest.approx(90.13)
    assert args[2] == pytest.approx(30.12)


@pytest.mark.ui
def test_click_to_move_shifted_with_alignment_workarea_origin(
    app_and_window, mocker
):
    """Click-to-move keeps the pointer shift when the workarea origin
    is the active reference."""
    _app, win = app_and_window
    machine = get_context().config.machine
    assert machine is not None
    _enable_pointer_alignment(machine)
    machine.set_wcs_origin_is_workarea_origin(True)
    machine.set_work_margins(5.0, 7.0, 0.0, 0.0)
    machine.set_gcode_precision(2)

    move_to = mocker.patch.object(win.machine_cmd, "move_to")

    win._on_move_head_requested(None, x=100.126, y=50.124)

    move_to.assert_called_once()
    args = move_to.call_args.args
    assert args[0] is machine
    assert args[1] == pytest.approx(85.13)
    assert args[2] == pytest.approx(30.12)


@pytest.mark.ui
def test_move_head_here_shifted_with_alignment_workarea_origin(
    app_and_window, mocker
):
    """Move-Head-Here keeps the pointer shift when the workarea origin
    is the active reference."""
    _app, win = app_and_window
    machine = get_context().config.machine
    assert machine is not None
    _enable_pointer_alignment(machine)
    machine.set_wcs_origin_is_workarea_origin(True)
    machine.set_work_margins(5.0, 7.0, 0.0, 0.0)
    win.surface.right_click_machine_pos = (100.0, 50.0)

    move_to = mocker.patch.object(win.machine_cmd, "move_to")

    win.on_move_head_here_clicked(None, None)

    move_to.assert_called_once()
    args = move_to.call_args.args
    assert args[0] is machine
    assert args[1] == pytest.approx(85.0)
    assert args[2] == pytest.approx(30.0)


@pytest.mark.ui
def test_click_to_set_work_origin_uses_machine_precision(
    app_and_window, mocker
):
    """Click-to-zero rounds coordinates to the machine's G-code precision."""
    _app, win = app_and_window
    machine = get_context().config.machine
    assert machine is not None
    machine.set_gcode_precision(3)

    set_work_origin = mocker.patch.object(machine, "set_work_origin")
    add_coroutine = mocker.patch(
        "rayforge.ui_gtk.mainwindow.task_mgr.add_coroutine"
    )

    win._on_work_zero_requested(None, x=12.3456, y=7.8914)

    add_coroutine.assert_called_once()
    asyncio.run(add_coroutine.call_args.args[0](None))
    set_work_origin.assert_awaited_once_with(12.346, 7.891, 0.0)


@pytest.mark.ui
def test_move_head_here_shifted_with_alignment(app_and_window, mocker):
    """Move-Head-Here commands are shifted by -offset while pointer
    alignment is on, so the pointer dot lands on the chosen spot."""
    _app, win = app_and_window
    machine = get_context().config.machine
    assert machine is not None
    _enable_pointer_alignment(machine)
    win.surface.right_click_machine_pos = (100.0, 50.0)

    move_to = mocker.patch.object(win.machine_cmd, "move_to")

    win.on_move_head_here_clicked(None, None)

    move_to.assert_called_once()
    args = move_to.call_args.args
    assert args[0] is machine
    assert args[1] == pytest.approx(90.0)
    assert args[2] == pytest.approx(30.0)


def _add_machine(mgr, context, name: str) -> Machine:
    machine = Machine(context)
    machine.name = name
    machine.auto_connect = False
    mgr.add_machine(machine)
    return machine


@pytest.mark.ui
def test_machine_menu_lists_machines(app_and_window):
    """The Machine menu lists every configured machine, sorted by name."""
    _app, win = app_and_window
    context = get_context()
    mgr = context.machine_mgr
    machine_b = _add_machine(mgr, context, "Machine B")
    machine_a = _add_machine(mgr, context, "Machine A")
    context.config.set_machine(machine_a)
    process_events_for_duration(0.3)

    section = win.menu_model.dynamic_machines_section
    labels = [
        section.get_item_attribute_value(i, "label", None).get_string()
        for i in range(section.get_n_items())
    ]
    assert len(labels) == len(mgr.get_machines())
    assert {machine_a.name, machine_b.name} <= set(labels)
    assert labels == sorted(labels)

    action = win.action_manager.get_action("select-machine")
    assert action.get_state().get_string() == machine_a.id


@pytest.mark.ui
def test_machine_menu_selection_switches_active_machine(app_and_window):
    """Activating a machine entry makes that machine the active one."""
    _app, win = app_and_window
    context = get_context()
    mgr = context.machine_mgr
    machine_a = _add_machine(mgr, context, "Machine A")
    machine_b = _add_machine(mgr, context, "Machine B")
    context.config.set_machine(machine_a)
    process_events_for_duration(0.3)

    action = win.action_manager.get_action("select-machine")
    action.activate(GLib.Variant.new_string(machine_b.id))
    process_events_for_duration(0.8)

    assert context.config.machine is machine_b
    assert action.get_state().get_string() == machine_b.id


@pytest.mark.ui
def test_machine_with_unavailable_driver_shows_warning_banner(app_and_window):
    """A machine naming a driver this build does not provide is
    reported in the machine warning banner of the toolbar."""
    _app, win = app_and_window
    context = get_context()
    machine = _add_machine(context.machine_mgr, context, "Missing driver")
    machine.driver_name = "RemovedAddonDriver"
    context.config.set_machine(machine)
    process_events_for_duration(0.3)

    win._update_actions_and_ui()

    assert win.toolbar.machine_warning_box.get_visible()
    assert win.toolbar.warning_label.get_label() == "Driver not available"
    tooltip = win.toolbar.machine_warning_box.get_tooltip_text()
    assert "RemovedAddonDriver" in tooltip
    assert "Missing driver" in tooltip


@pytest.mark.ui
def test_machine_manage_action_opens_machines_page(app_and_window, mocker):
    """The Manage Machines entry opens Settings on the Machines page."""
    _app, win = app_and_window
    settings_cls = mocker.patch("rayforge.ui_gtk.mainwindow.SettingsWindow")

    win.action_manager.get_action("machine-manage").activate(None)

    settings_cls.assert_called_once()
    assert settings_cls.call_args.kwargs["initial_page"] == "machines"


@pytest.mark.ui
def test_workflow_eye_toggles_visibility_only(app_and_window):
    _app, win = app_and_window
    workflow = win.doc_editor.doc.active_layer.workflows[0]
    tree = win.sidebar.operations_tree

    row = tree.find_row(workflow.uid)
    assert row is not None and row.spec.on
    tree.on_eye_toggled(row.spec)
    process_events_for_duration(0.3)
    assert workflow.visible is False
    assert workflow.enabled is True
    row = tree.find_row(workflow.uid)
    assert row is not None and not row.spec.on

    tree.on_eye_toggled(row.spec)
    process_events_for_duration(0.3)
    assert workflow.visible is True
    row = tree.find_row(workflow.uid)
    assert row is not None and row.spec.on

    win.doc_editor.workflow.set_workflow_enabled(workflow, False)
    process_events_for_duration(0.3)
    assert workflow.visible is True
    row = tree.find_row(workflow.uid)
    assert row is not None
    assert row.spec.on
    assert row.spec.disabled
    assert row.has_css_class("rf-workflow-disabled")


@pytest.mark.ui
def test_workflow_context_menu_enables_the_workflow(app_and_window):
    _app, win = app_and_window
    workflow = win.doc_editor.doc.active_layer.workflows[0]
    tree = win.sidebar.operations_tree
    win.doc_editor.workflow.set_workflow_enabled(workflow, False)
    process_events_for_duration(0.3)
    assert not workflow.enabled

    items = tree._workflow_menu_items(workflow)
    assert items[1][0] == "Enable Workflow"
    items[1][1]()
    process_events_for_duration(0.3)

    assert workflow.enabled is True


@pytest.mark.ui
def test_adding_a_step_updates_workflow_properties(app_and_window):
    from rayforge.core.step import Step

    _app, win = app_and_window
    workflow = win.doc_editor.doc.active_layer.workflows[0]
    win.sidebar.select_item(workflow)
    process_events_for_duration(0.3)

    provider = next(
        p
        for p in win.item_props_widget.providers
        if isinstance(p, WorkflowPropertyProvider)
    )
    step = Step(typelabel="Contour", name="New Cut")
    workflow.add_step(step)
    process_events_for_duration(0.3)

    assert win.item_revealer.get_reveal_child()
    expected_count = len(workflow.steps)
    assert provider._step_list is not None
    assert len(list(provider._step_list.draglist)) == expected_count
    expected = (
        f"{expected_count} step"
        if expected_count == 1
        else f"{expected_count} steps"
    )
    assert (
        win.item_props_widget._main_expander.subtitle_label.get_text()
        == expected
    )


@pytest.mark.ui
def test_adding_a_workflow_refreshes_the_quick_colors(app_and_window):
    _app, win = app_and_window
    layer = win.doc_editor.doc.active_layer
    bar = win.sidebar.operations_tree._bar
    before = set(bar.quick_colors)
    chosen = bar.quick_colors[0]
    count = len(layer.workflows)

    bar.workflow_requested.send(bar, color=chosen)
    process_events_for_duration(0.3)

    assert len(layer.workflows) == count + 1
    assert chosen not in bar.quick_colors
    assert set(bar.quick_colors) != before


@pytest.mark.ui
def test_reordering_steps_keeps_the_workflow_selected(app_and_window):
    from rayforge.core.step import Step

    _app, win = app_and_window
    workflow = win.doc_editor.doc.active_layer.workflows[0]
    second = Step(typelabel="Engrave", name="Second")
    workflow.add_step(second)
    win.sidebar.select_item(workflow)
    process_events_for_duration(0.3)

    workflow.set_steps(list(reversed(workflow.steps)))
    process_events_for_duration(0.3)

    assert win._sidebar_item is workflow
    assert win.item_revealer.get_reveal_child()
    assert win.sidebar.operations_tree._selected == {workflow.uid}


@pytest.mark.ui
def test_empty_canvas_selection_keeps_the_sidebar_workflow(app_and_window):
    _app, win = app_and_window
    workflow = win.doc_editor.doc.active_layer.workflows[0]
    win.sidebar.select_item(workflow)
    process_events_for_duration(0.3)

    win.surface.selection_changed.send(
        win.surface, elements=[], active_element=None
    )
    process_events_for_duration(0.2)

    assert win._sidebar_item is workflow
    assert win.item_revealer.get_reveal_child()
    assert win.sidebar.operations_tree._selected == {workflow.uid}


@pytest.mark.ui
def test_tree_context_menu_actions_fire(app_and_window):
    from rayforge.doceditor.tree.node import show_row_menu

    _app, win = app_and_window
    row = next(iter(win.sidebar.operations_tree.rows()))
    events = []
    popover = show_row_menu(row, [("First", lambda: events.append(1))])
    process_events_for_duration(0.2)

    popover.activate_action("row.item-0", None)
    process_events_for_duration(0.3)

    popover.popdown()
    assert events == [1]


@pytest.mark.ui
def test_stock_is_drawn_only_once(app_and_window):
    from raygeo.geo import Geometry

    from rayforge.core.stock import StockItem
    from rayforge.core.stock_asset import StockAsset
    from rayforge.ui_gtk.canvas2d.elements.layer import LayerElement
    from rayforge.ui_gtk.canvas2d.elements.stock import StockElement

    _app, win = app_and_window
    asset = StockAsset(name="Stock", geometry=Geometry())
    win.doc_editor.doc.add_asset(asset)
    item = StockItem(stock_asset_uid=asset.uid, name="Stock")
    win.doc_editor.doc.active_layer.add_child(item)
    process_events_for_duration(0.3)

    elements = list(win.surface.find_by_type(StockElement))
    assert len(elements) == 1
    stock_element = elements[0]
    assert stock_element.parent is win.surface.root
    layer_element = next(iter(win.surface.find_by_type(LayerElement)))
    root_children = win.surface.root.children
    assert root_children.index(stock_element) < root_children.index(
        layer_element
    )


@pytest.mark.ui
def test_workflow_visibility_controls_canvas_ops(app_and_window):
    from rayforge.ui_gtk.canvas2d.elements.step import StepElement
    from rayforge.ui_gtk.canvas2d.elements.workpiece import (
        WorkPieceElement,
    )

    _app, win = app_and_window
    layer = win.doc_editor.doc.active_layer
    workflow = layer.workflows[0]
    step = workflow.steps[0]
    layer.add_child(WorkPiece("Part"))
    process_events_for_duration(0.3)
    element = next(
        elem
        for elem in win.surface.find_by_type(StepElement)
        if elem.data is step
    )
    assert element.visible

    workflow.set_visible(False)
    process_events_for_duration(0.2)
    assert element.visible is False
    for wp_elem in win.surface.find_by_type(WorkPieceElement):
        assert wp_elem._ops_visibility.get(step.uid) is False

    workflow.set_visible(True)
    workflow.set_enabled(False)
    process_events_for_duration(0.2)
    assert element.visible is False
    for wp_elem in win.surface.find_by_type(WorkPieceElement):
        assert wp_elem._ops_visibility.get(step.uid) is False


@pytest.mark.ui
def test_workflow_eye_toggle_hides_canvas_ops(app_and_window):
    from rayforge.ui_gtk.canvas2d.elements.step import StepElement
    from rayforge.ui_gtk.canvas2d.elements.workpiece import (
        WorkPieceElement,
    )

    _app, win = app_and_window
    layer = win.doc_editor.doc.active_layer
    workflow = layer.workflows[0]
    step = workflow.steps[0]
    layer.add_child(WorkPiece("Part"))
    process_events_for_duration(0.3)
    tree = win.sidebar.operations_tree
    row = tree.find_row(workflow.uid)
    assert row is not None
    element = next(
        elem
        for elem in win.surface.find_by_type(StepElement)
        if elem.data is step
    )

    tree.on_eye_toggled(row.spec)
    process_events_for_duration(0.3)

    assert workflow.visible is False
    assert element.visible is False
    for wp_elem in win.surface.find_by_type(WorkPieceElement):
        assert wp_elem._ops_visibility.get(step.uid) is False


@pytest.mark.ui
def test_stock_transform_refreshes_the_3d_scene(app_and_window):
    from unittest.mock import MagicMock

    _app, win = app_and_window
    win.view_stack.get_visible_child_name = lambda: "3d"
    win.canvas3d = MagicMock()
    win.canvas3d.has_stale_job.return_value = False

    win._on_doc_transform_changed(win.doc_editor.doc)
    process_events_for_duration(0.3)

    win.canvas3d.update_scene_from_doc.assert_called()
