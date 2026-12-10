# flake8: noqa: E402
import asyncio
import gc
import logging
import os
import sys
import threading
import time
from pathlib import Path
from unittest.mock import PropertyMock

import pytest

from rayforge.context import get_context
from rayforge.core.color import ColorSet
from rayforge.core.group import Group
from rayforge.core.setup import Setup
from rayforge.core.step import Step
from rayforge.core.workflow import WorkflowByStep
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.node import CheckMenuItem
from rayforge.doceditor.tree.target_node import TargetNode
from rayforge.machine.job_status import JobKind, JobOutcome
from rayforge.machine.models.laser import LaserHead
from rayforge.machine.models.machine import Machine
from rayforge.ui_gtk.canvas2d.ops_cache_registry import registry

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

from rayforge.ui_gtk import mainwindow as mainwindow_module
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
def app_and_window(ui_context_initializer, request, monkeypatch):
    """Sets up the Adw.Application and MainWindow without blocking."""
    from rayforge.ui_gtk import sim3d

    sim3d.initialize()
    assert sim3d.initialized, "Canvas3D failed to initialize"

    # No test needs a realized 3D canvas; the one 3D test replaces it
    # with a mock. Skipping it avoids a GL context per window.
    monkeypatch.setattr(mainwindow_module, "canvas3d_initialized", False)

    # Keep test windows free of onboarding dialogs and network update
    # checks; both add startup latency and unrelated windows.
    config = ui_context_initializer.config
    config.usage_consent_date = ""
    config.setup_completed = True
    config.check_for_app_updates = False
    config.check_for_addon_updates = False

    settings = Gtk.Settings.get_default()
    if settings is not None:
        settings.set_property("gtk-enable-animations", False)

    registry_baseline = registry.live_element_count()
    win = None

    class TestApp(Adw.Application):
        win: MainWindow | None = None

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
        # Drop the test app's strong reference so the window can be
        # collected after it is destroyed.
        app.win = None
        # Destroying avoids the unsaved-changes dialog, whose save
        # response would open a file chooser.
        win.destroy()
        app.quit()
    process_events_for_duration(0.2)
    # Destroy handlers synchronize the canvas from the document, so the
    # elements are released only after the window is gone.
    if win:
        win.surface.remove_all()
    assert registry.live_element_count() == registry_baseline, (
        "Canvas elements outlived the window teardown"
    )
    gc.collect()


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

    # The sidebar rebuild and inline entry creation may take longer on a
    # busy CI runner, so poll instead of relying on a fixed delay.
    row = None
    entry = None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        process_events_for_duration(0.05)
        row = win.sidebar.tree.find_row(wp.uid)
        if row is not None:
            entry = _find_entry(row)
            if entry is not None:
                break
    assert row is not None
    assert entry is not None
    assert entry.get_text() == wp.name


@pytest.mark.ui
def test_sidebar_shows_all_parts_regardless_of_setup(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    setup = Setup("Second")
    doc.add_setup(setup)
    first = WorkPiece("Sidebar A")
    second = WorkPiece("Sidebar B")
    doc.add_child(first)
    doc.add_child(second)
    process_events_for_duration(0.3)

    assert win.sidebar.get_visible()
    assert win.sidebar.tree.find_row(first.uid) is not None
    assert win.sidebar.tree.find_row(second.uid) is not None
    assert win.sidebar.tree.find_row(setup.uid) is not None


@pytest.mark.ui
def test_sidebar_sections_fold(app_and_window):
    _app, win = app_and_window
    part = WorkPiece("Foldable")
    win.doc_editor.doc.add_child(part)
    process_events_for_duration(0.3)

    row = win.sidebar.tree.find_row("section:parts")
    assert row is not None
    win.sidebar.tree.on_twisty_toggled(row.spec)
    process_events_for_duration(0.2)

    assert win.sidebar.tree.find_row(part.uid) is None

    row = win.sidebar.tree.find_row("section:parts")
    assert row is not None
    win.sidebar.tree.on_twisty_toggled(row.spec)
    process_events_for_duration(0.2)

    assert win.sidebar.tree.find_row(part.uid) is not None


def _drop_row(tree, source, target):
    """Drops the row *source* onto *target*, as a drag would.

    The point is the middle of the row at its own indent, which is the
    zone that means "into this row".
    """
    from rayforge.doceditor.tree.drag_drop import drag_payload

    start = target.translate_coordinates(tree.tree_widget, 0, 0)
    assert start is not None
    x = target.row_indent(target.spec) + 20
    y = start[1] + target.get_height() / 2
    return tree.drag.on_drop(None, drag_payload(source.spec), x, y)


@pytest.mark.ui
def test_drop_part_on_workflow_assigns_it_to_all_steps(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    workflow = doc.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    part_a = WorkPiece("Part A")
    part_b = WorkPiece("Part B")
    doc.add_child(part_a)
    doc.add_child(part_b)
    step.set_target_uids([part_a.uid])
    workflow.add_step(step)
    process_events_for_duration(0.3)

    part_row = win.sidebar.tree.find_row(part_b.uid)
    workflow_row = win.sidebar.tree.find_row(workflow.uid)
    assert part_row is not None and workflow_row is not None

    dropped = _drop_row(win.sidebar.tree, part_row, workflow_row)

    assert dropped is True
    assert step.target_uids == [part_a.uid, part_b.uid]

    win.doc_editor.history_manager.undo()
    assert step.target_uids == [part_a.uid]


@pytest.mark.ui
def test_drop_part_on_empty_step_assigns_it(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    workflow = doc.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    workflow.add_step(step)
    part = WorkPiece("Part")
    doc.add_child(part)
    process_events_for_duration(0.3)

    part_row = win.sidebar.tree.find_row(part.uid)
    step_row = win.sidebar.tree.find_row(step.uid)
    assert part_row is not None and step_row is not None

    dropped = _drop_row(win.sidebar.tree, part_row, step_row)

    assert dropped is True
    assert step.target_uids == [part.uid]


@pytest.mark.ui
def test_drop_duplicate_part_on_step_is_noop(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    workflow = doc.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    part = WorkPiece("Part")
    doc.add_child(part)
    step.set_target_uids([part.uid])
    workflow.add_step(step)
    process_events_for_duration(0.3)

    part_row = win.sidebar.tree.find_row(part.uid)
    step_row = win.sidebar.tree.find_row(step.uid)
    assert part_row is not None and step_row is not None

    dropped = _drop_row(win.sidebar.tree, part_row, step_row)

    assert dropped is False
    assert step.target_uids == [part.uid]


@pytest.mark.ui
def test_delete_on_operations_part_removes_step_assignment(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    workflow = doc.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    part = WorkPiece("Part")
    doc.add_child(part)
    step.set_target_uids([part.uid])
    workflow.add_step(step)
    win.sidebar.tree.expand(workflow.uid)
    win.sidebar.tree.expand(step.uid)
    process_events_for_duration(0.3)

    part_row = win.sidebar.tree.find_target_row(part.uid)
    assert part_row is not None and part_row.spec.parent_uid == step.uid
    win.sidebar.tree.on_row_activated(part_row.spec)
    win.on_menu_remove(None, None)

    assert part in doc.content_items
    assert step.target_uids == []

    win.doc_editor.history_manager.undo()
    assert step.target_uids == [part.uid]


@pytest.mark.ui
def test_delete_on_second_step_row_removes_that_assignment(app_and_window):
    """Removing a part acts on the step whose row was clicked.

    The same workpiece is listed under every step that targets it, and
    those rows share its uid. Before the row identity included its
    parent step, the removal resolved by uid and hit whichever row came
    first in the tree.
    """
    _app, win = app_and_window
    doc = win.doc_editor.doc
    workflow = doc.workflows[0]
    part = WorkPiece("Part")
    doc.add_child(part)
    first = Step(typelabel="Contour", name="First")
    second = Step(typelabel="Contour", name="Second")
    for step in (first, second):
        step.set_target_uids([part.uid])
        workflow.add_step(step)
    tree = win.sidebar.tree
    tree.expand(workflow.uid)
    tree.expand(first.uid)
    tree.expand(second.uid)
    process_events_for_duration(0.3)

    second_row = next(
        row
        for row in tree.rows()
        if isinstance(row, TargetNode) and row.spec.parent_uid == second.uid
    )
    tree.on_row_activated(second_row.spec)
    win.on_menu_remove(None, None)

    assert first.target_uids == [part.uid]
    assert second.target_uids == []


@pytest.mark.ui
def test_part_delete_request_removes_the_part(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    workflow = doc.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    part = WorkPiece("Part")
    doc.add_child(part)
    step.set_target_uids([part.uid])
    workflow.add_step(step)
    process_events_for_duration(0.3)

    win.sidebar.tree.target_delete_requested.send(
        win.sidebar.tree, target=part
    )
    process_events_for_duration(0.2)

    assert part not in doc.content_items

    win.doc_editor.history_manager.undo()
    assert part in doc.content_items


@pytest.mark.ui
def test_part_drag_over_workflow_shows_drop_feedback(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    workflow = doc.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    part = WorkPiece("Part")
    doc.add_child(part)
    step.set_target_uids([part.uid])
    workflow.add_step(step)
    process_events_for_duration(0.3)

    row = win.sidebar.tree.find_row(workflow.uid)
    assert row is not None
    start = row.translate_coordinates(win.sidebar.tree.tree_widget, 0, 0)
    assert start is not None
    try:
        action = win.sidebar.tree.drag.on_motion(None, 0, start[1] + 1)
        assert action == Gdk.DragAction.MOVE
        marked = [
            candidate
            for candidate in win.sidebar.tree.rows()
            if candidate.has_css_class("drop-above")
        ]
        assert len(marked) == 1
    finally:
        win.sidebar.tree.clear_drop_markers()


@pytest.mark.ui
def test_drop_part_on_step_assigns_it(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    workflow = doc.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    part_a = WorkPiece("Part A")
    part_b = WorkPiece("Part B")
    doc.add_child(part_a)
    doc.add_child(part_b)
    step.set_target_uids([part_a.uid])
    workflow.add_step(step)
    process_events_for_duration(0.3)

    part_row = win.sidebar.tree.find_row(part_b.uid)
    step_row = win.sidebar.tree.find_row(step.uid)
    assert part_row is not None and step_row is not None

    dropped = _drop_row(win.sidebar.tree, part_row, step_row)

    assert dropped is True
    assert step.target_uids == [part_a.uid, part_b.uid]

    win.doc_editor.history_manager.undo()
    assert step.target_uids == [part_a.uid]


@pytest.mark.ui
def test_drop_part_on_workflow_without_steps_is_rejected(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    workflow = WorkflowByStep("Empty")
    workflow.setup_uid = doc.setups[0].uid
    doc.add_child(workflow)
    part = WorkPiece("Part")
    doc.add_child(part)
    process_events_for_duration(0.3)

    part_row = win.sidebar.tree.find_row(part.uid)
    workflow_row = win.sidebar.tree.find_row(workflow.uid)
    assert part_row is not None and workflow_row is not None

    dropped = _drop_row(win.sidebar.tree, part_row, workflow_row)

    assert dropped is False
    assert workflow.workpieces == []


@pytest.mark.ui
def test_sidebar_selection_drives_the_canvas_selection(app_and_window):
    _app, win = app_and_window
    wp = WorkPiece("Pick me")
    win.doc_editor.doc.add_child(wp)
    process_events_for_duration(0.2)

    win.sidebar.select_item(wp)
    process_events_for_duration(0.2)
    assert list(win.surface.get_selected_items()) == [wp]
    row = win.sidebar.tree.find_row(wp.uid)
    assert row is not None and row.has_css_class("selected-row")

    win.surface.select_items([])
    process_events_for_duration(0.2)
    row = win.sidebar.tree.find_row(wp.uid)
    assert row is not None and not row.spec.selected


@pytest.mark.ui
def test_sidebar_shift_click_selects_parts_on_the_canvas(app_and_window):
    _app, win = app_and_window
    first, second, third = (
        WorkPiece("First"),
        WorkPiece("Second"),
        WorkPiece("Third"),
    )
    for part in (first, second, third):
        win.doc_editor.doc.add_child(part)
    process_events_for_duration(0.3)

    rows = [
        win.sidebar.tree.find_row(part.uid) for part in (first, second, third)
    ]
    assert all(row is not None for row in rows)

    win.sidebar.tree.on_row_activated(rows[0].spec, row=rows[0])
    process_events_for_duration(0.2)
    win.sidebar.tree.on_row_activated(rows[2].spec, row=rows[2], extend=True)
    process_events_for_duration(0.2)

    selected = list(win.surface.get_selected_items())
    assert set(selected) == {first, second, third}
    assert set(win.item_props_widget.items) == {first, second, third}
    for part in (first, second, third):
        row = win.sidebar.tree.find_row(part.uid)
        assert row is not None and row.has_css_class("selected-row")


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

    win.main_stack.add_named(Gtk.Box(), "test-modal")
    win.open_modal_page("test-modal")
    process_events_for_duration(0.2)
    assert not win.sidebar.get_visible()

    win.close_modal_page()
    process_events_for_duration(0.2)
    assert win.sidebar.get_visible()


@pytest.mark.ui
def test_part_visibility_hides_only_the_base_image(app_and_window):
    _app, win = app_and_window
    wp = WorkPiece("Hidden part")
    win.doc_editor.doc.add_child(wp)
    process_events_for_duration(0.2)
    element = next(
        elem
        for elem in win.surface.find_by_type(WorkPieceElement)
        if elem.data is wp
    )
    row = win.sidebar.tree.find_row(wp.uid)
    assert element.visible and row is not None
    assert element.is_base_image_rendered()

    win.sidebar.tree.on_eye_toggled(row.spec)
    process_events_for_duration(0.3)

    assert wp.visible is False
    assert element.is_base_image_rendered() is False
    # The element stays visible so its ops overlay keeps drawing.
    assert element.visible is True


@pytest.mark.ui
def test_group_visibility_hides_child_images_only(app_and_window):
    _app, win = app_and_window
    group = Group("Hidden group")
    part = WorkPiece("Child part")
    group.add_child(part)
    win.doc_editor.doc.add_child(group)
    process_events_for_duration(0.2)
    element = next(
        elem
        for elem in win.surface.find_by_type(WorkPieceElement)
        if elem.data is part
    )
    row = win.sidebar.tree.find_row(group.uid)
    assert row is not None
    assert element.is_base_image_rendered()

    win.sidebar.tree.on_eye_toggled(row.spec)
    process_events_for_duration(0.3)

    assert group.visible is False
    assert element.is_base_image_rendered() is False
    assert element.visible is True


@pytest.mark.ui
def test_overlay_workpiece_toggle_hides_all_base_images(app_and_window):
    _app, win = app_and_window
    wp = WorkPiece("Global part")
    win.doc_editor.doc.add_child(wp)
    process_events_for_duration(0.2)
    element = next(
        elem
        for elem in win.surface.find_by_type(WorkPieceElement)
        if elem.data is wp
    )
    button = win._surface_vis_overlay.workpiece_button
    assert button is not None
    assert button.get_action_name() == "win.show_workpieces"
    assert button.get_active() is True
    assert element.is_base_image_rendered()

    action = win.action_manager.get_action("show_workpieces")
    action.change_state(GLib.Variant.new_boolean(False))
    process_events_for_duration(0.3)

    assert get_context().config.canvas_view.show_workpieces is False
    assert wp.visible is True
    assert element.visible is True
    assert element.is_base_image_rendered() is False
    assert button.get_active() is False

    action.change_state(GLib.Variant.new_boolean(True))
    process_events_for_duration(0.3)

    assert get_context().config.canvas_view.show_workpieces is True
    assert element.is_base_image_rendered()
    assert button.get_active() is True


@pytest.mark.ui
def test_space_toggles_visibility_of_selected_parts(app_and_window):
    """Space hides and shows the parts selected in the tree."""
    _app, win = app_and_window
    wp = WorkPiece("Space part")
    win.doc_editor.doc.add_child(wp)
    process_events_for_duration(0.2)
    tree = win.sidebar.tree
    row = tree.find_row(wp.uid)
    assert row is not None
    tree.on_row_activated(row.spec, row=row)
    row.grab_focus()
    process_events_for_duration(0.1)

    assert tree.activate_action("tree.toggle-visibility", None)
    process_events_for_duration(0.3)

    assert wp.visible is False
    focused = win.get_focus()
    assert focused is not None and focused.spec.uid == wp.uid

    assert tree.activate_action("tree.toggle-visibility", None)
    process_events_for_duration(0.3)

    assert wp.visible is True


@pytest.mark.ui
def test_sidebar_sections_are_in_expected_order(app_and_window):
    _app, win = app_and_window

    uids = [
        row.spec.uid
        for row in win.sidebar.tree.rows()
        if row.spec.kind == "section"
    ]

    assert uids == [
        "section:stock",
        "section:parts",
        "section:setups",
        "section:operations",
    ]


@pytest.mark.ui
def test_empty_sections_show_a_placeholder(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    tree = win.sidebar.tree

    assert tree.find_row("placeholder:stock") is not None
    assert tree.find_row("placeholder:parts") is not None

    part = WorkPiece("Part")
    doc.add_child(part)
    process_events_for_duration(0.2)

    assert tree.find_row("placeholder:parts") is None
    assert tree.find_row(part.uid) is not None


@pytest.mark.ui
def test_setup_checkbox_activates_its_setup(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    first = doc.setups[0]
    second = Setup("Second")
    doc.add_setup(second)
    process_events_for_duration(0.2)

    row = win.sidebar.tree.find_row(second.uid)
    assert row is not None
    win.sidebar.tree.on_setup_activated(row.spec)
    process_events_for_duration(0.2)

    assert doc.active_setup is second
    assert win.sidebar.tree.find_row(second.uid).spec.active is True
    assert win.sidebar.tree.find_row(first.uid).spec.active is False


@pytest.mark.ui
def test_canvas_follows_the_active_setup_mode(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    rotary = doc.setups[0]
    win.doc_editor.setup.set_setup_rotary_enabled(rotary, True)
    flat = Setup("Flat")
    doc.add_setup(flat)
    process_events_for_duration(0.2)

    doc.set_active_setup(flat)
    process_events_for_duration(0.2)
    assert win.surface._is_rotary_active() is False

    doc.set_active_setup(rotary)
    process_events_for_duration(0.2)
    assert win.surface._is_rotary_active() is True


@pytest.mark.ui
def test_sidebar_adds_a_setup(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    count = len(doc.setups)

    win.sidebar.tree.add_requested.send(win.sidebar.tree, section="setups")
    process_events_for_duration(0.2)

    assert len(doc.setups) == count + 1
    assert doc.setups[-1].name == "Setup 2"
    dialog = win.sidebar._setup_settings_dialog
    assert dialog is not None
    assert dialog.setup is doc.setups[-1]
    win.sidebar._close_setup_settings()


@pytest.mark.ui
def test_sidebar_adds_stock_from_its_section(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    count = len(doc.stock_items)

    win.sidebar.tree.add_requested.send(win.sidebar.tree, section="stock")
    process_events_for_duration(0.2)

    assert len(doc.stock_items) == count + 1


@pytest.mark.ui
def test_double_click_stock_opens_properties(app_and_window):
    _app, win = app_and_window
    win.doc_editor.stock.add_stock()
    process_events_for_duration(0.2)
    stock = win.doc_editor.doc.stock_items[0]
    row = win.sidebar.tree.find_row(stock.uid)
    assert row is not None

    win.sidebar.tree.on_row_double_clicked(row.spec)
    process_events_for_duration(0.2)

    dialog = win.sidebar._stock_properties_dialog
    assert dialog is not None
    assert dialog.stock_item is stock
    win.sidebar._close_stock_properties()


@pytest.mark.ui
def test_sidebar_parts_section_requests_import(app_and_window, mocker):
    _app, win = app_and_window
    start_import = mocker.patch(
        "rayforge.ui_gtk.mainwindow.start_interactive_import"
    )
    calls = []

    def on_import(sender):
        calls.append(sender)

    win.sidebar.import_requested.connect(on_import, weak=False)

    win.sidebar.tree.add_requested.send(win.sidebar.tree, section="parts")

    assert calls == [win.sidebar]
    start_import.assert_called_once_with(win, win.doc_editor)


@pytest.mark.ui
def test_sidebar_adds_a_workflow_from_its_section(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    count = len(doc.workflows)

    win.sidebar.tree.add_requested.send(win.sidebar.tree, section="operations")
    process_events_for_duration(0.2)

    assert len(doc.workflows) == count + 1
    assert doc.workflows[-1].setup is doc.setups[0]
    dialog = win.sidebar._workflow_settings_dialog
    assert dialog is not None
    assert dialog.workflow is doc.workflows[-1]
    assert dialog.stack.get_visible_child_name() == "workflow"
    assert dialog.empty_steps_box.get_visible()

    step = Step(typelabel="Contour", name="Cut")
    dialog.workflow.add_step(step)
    process_events_for_duration(0.2)

    assert not dialog.empty_steps_box.get_visible()
    assert dialog.step_list is not None
    assert len(list(dialog.step_list.draglist)) == 1

    dialog.btn_post_processing.set_active(True)
    process_events_for_duration(0.2)
    assert dialog.stack.get_visible_child_name() == "post-processing"

    win.sidebar._close_workflow_settings()


@pytest.mark.ui
def test_new_workflow_uses_the_active_setup(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    second = Setup("Second")
    doc.add_setup(second)
    doc.set_active_setup(second)
    process_events_for_duration(0.2)

    win.sidebar.tree.add_requested.send(win.sidebar.tree, section="operations")
    process_events_for_duration(0.2)

    assert doc.workflows[-1].setup is second
    win.sidebar._close_workflow_settings()


@pytest.mark.ui
def test_workflow_settings_delete_clears_the_selection(app_and_window):
    _app, win = app_and_window
    workflow = win.doc_editor.doc.workflows[0]
    win.sidebar.select_item(workflow)
    win.sidebar.tree.workflow_settings_requested.send(
        win.sidebar.tree, workflow=workflow
    )
    process_events_for_duration(0.2)

    dialog = win.sidebar._workflow_settings_dialog
    assert dialog is not None
    dialog.delete_button.emit("clicked")
    process_events_for_duration(0.2)

    assert workflow not in win.doc_editor.doc.workflows
    assert win.sidebar.tree.selected_uids == set()


@pytest.mark.ui
def test_sidebar_deletes_an_unused_setup(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    setup = Setup("Unused")
    doc.add_setup(setup)
    process_events_for_duration(0.2)

    win.sidebar.tree.setup_delete_requested.send(win.sidebar.tree, setup=setup)
    process_events_for_duration(0.2)

    assert setup not in doc.setups


@pytest.mark.ui
def test_sidebar_refuses_to_delete_a_used_setup(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    setup = doc.setups[0]
    assert setup.workflows

    win.sidebar.tree.setup_delete_requested.send(win.sidebar.tree, setup=setup)
    process_events_for_duration(0.2)

    assert setup in doc.setups


@pytest.mark.ui
def test_sidebar_opens_setup_settings(app_and_window):
    _app, win = app_and_window
    setup = win.doc_editor.doc.setups[0]
    win.sidebar.tree.setup_settings_requested.send(
        win.sidebar.tree, setup=setup
    )
    process_events_for_duration(0.2)

    dialog = win.sidebar._setup_settings_dialog
    assert dialog is not None
    assert dialog.setup is setup

    win.sidebar._close_setup_settings()
    process_events_for_duration(0.1)
    assert win.sidebar._setup_settings_dialog is None


@pytest.mark.ui
def test_workflow_selection_shows_workflow_properties(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    workflow = doc.workflows[0]
    part = WorkPiece("Part")
    doc.add_child(part)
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
    settings_button = win.item_props_widget._workflow_settings_button
    assert settings_button.get_visible()
    assert provider._step_list is not None
    assert provider._step_list.workflow is workflow
    assert (
        win.item_props_widget._main_expander.title_label.get_text()
        == workflow.name
    )

    settings_button.emit("clicked")
    process_events_for_duration(0.2)
    dialog = win.sidebar._workflow_settings_dialog
    assert dialog is not None
    assert dialog.workflow is workflow
    win.sidebar._close_workflow_settings()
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
    workflow = win.doc_editor.doc.setups[0].workflows[0]
    tree = win.sidebar.tree

    tree.workflow_settings_requested.send(tree, workflow=workflow)
    process_events_for_duration(0.3)

    dialog = win.sidebar._workflow_settings_dialog
    assert dialog is not None
    assert dialog.workflow is workflow

    dialog.close()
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
    setup = win.doc_editor.doc.setups[0]
    win.sidebar.tree.setup_settings_requested.send(
        win.sidebar.tree, setup=setup
    )
    process_events_for_duration(0.2)

    first = win.sidebar._setup_settings_dialog
    assert first is not None
    close_button = _find_button(first.get_content(), "Close")
    assert close_button is not None
    close_button.emit("clicked")
    process_events_for_duration(0.3)

    assert win.sidebar._setup_settings_dialog is None

    win.sidebar.tree.setup_settings_requested.send(
        win.sidebar.tree, setup=setup
    )
    process_events_for_duration(0.2)

    second = win.sidebar._setup_settings_dialog
    assert second is not None
    assert second is not first
    assert second.get_visible()

    second.close()
    process_events_for_duration(0.3)
    assert win.sidebar._setup_settings_dialog is None


@pytest.mark.ui
def test_workflow_color_change_refreshes_the_canvas_view(app_and_window):
    _app, win = app_and_window
    doc = win.doc_editor.doc
    workflow = doc.setups[0].workflows[0]
    view_manager = win.surface.editor.view_manager
    assert view_manager.current_view_context is not None

    win.doc_editor.workflow.set_workflow_color(workflow, "#ff0000")
    process_events_for_duration(0.3)

    context = view_manager.current_view_context
    assert context is not None
    color_set = ColorSet.from_dict(context.workflow_color_sets[workflow.uid])
    assert tuple(color_set.get_lut("cut")[-1][:3]) == pytest.approx(
        (1.0, 0.0, 0.0)
    )

    added = WorkflowByStep("Workflow 2")
    added.set_color("#00ff00")
    win.doc_editor.workflow.add_workflow(doc.active_setup, added)
    process_events_for_duration(0.3)

    context = view_manager.current_view_context
    assert context is not None
    assert added.uid in context.workflow_color_sets
    color_set = ColorSet.from_dict(context.workflow_color_sets[added.uid])
    assert tuple(color_set.get_lut("cut")[-1][:3]) == pytest.approx(
        (0.0, 1.0, 0.0)
    )


@pytest.mark.ui
def test_step_delete_request_removes_the_step(app_and_window):
    _app, win = app_and_window
    workflow = win.doc_editor.doc.setups[0].workflows[0]
    step = Step(typelabel="Contour")
    workflow.add_step(step)
    process_events_for_duration(0.2)

    tree = win.sidebar.tree
    tree.step_delete_requested.send(tree, step=step)
    process_events_for_duration(0.3)

    assert step not in workflow.steps

    win.doc_editor.history_manager.undo()
    assert step in workflow.steps


@pytest.mark.ui
def test_step_settings_open_from_the_tree(app_and_window):
    _app, win = app_and_window
    workflow = win.doc_editor.doc.setups[0].workflows[0]
    step = Step(typelabel="Contour")
    workflow.add_step(step)
    process_events_for_duration(0.2)

    from rayforge.ui_gtk.doceditor.step_settings.dialog import (
        StepSettingsDialog,
    )

    tree = win.sidebar.tree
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
    workflow = win.doc_editor.doc.setups[0].workflows[0]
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

    # The shift also applies when the workarea origin is the reference.
    machine.set_wcs_origin_is_workarea_origin(True)
    machine.set_work_margins(5.0, 7.0, 0.0, 0.0)
    move_to.reset_mock()

    win._on_move_head_requested(None, x=100.126, y=50.124)

    move_to.assert_called_once()
    args = move_to.call_args.args
    assert args[0] is machine
    assert args[1] == pytest.approx(85.13)
    assert args[2] == pytest.approx(30.12)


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

    # The shift also applies when the workarea origin is the reference.
    machine.set_wcs_origin_is_workarea_origin(True)
    machine.set_work_margins(5.0, 7.0, 0.0, 0.0)
    win.surface.right_click_machine_pos = (100.0, 50.0)
    move_to.reset_mock()

    win.on_move_head_here_clicked(None, None)

    move_to.assert_called_once()
    args = move_to.call_args.args
    assert args[0] is machine
    assert args[1] == pytest.approx(85.0)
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
def test_frame_actions_follow_pipeline_job_capability(app_and_window, mocker):
    """Frame actions stay disabled when no job can be assembled.

    The UI gates on the pipeline's own predicate rather than on a
    document-level approximation, so a click can never reach a job
    assembly that raises.
    """
    _app, win = app_and_window
    context = get_context()
    machine = _add_machine(context.machine_mgr, context, "Frame machine")
    machine.add_head(LaserHead())
    context.config.set_machine(machine)
    mocker.patch.object(
        win.doc_editor.pipeline, "can_generate_job", return_value=False
    )

    win._update_actions_and_ui()

    for action_name in (
        "machine-frame",
        "machine-frame-overscan",
        "machine-frame-outline",
        "machine-frame-outline-overscan",
    ):
        action = win.action_manager.get_action(action_name)
        assert not action.get_enabled()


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
    workflow = win.doc_editor.doc.setups[0].workflows[0]
    tree = win.sidebar.tree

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
    workflow = win.doc_editor.doc.setups[0].workflows[0]
    tree = win.sidebar.tree
    win.doc_editor.workflow.set_workflow_enabled(workflow, False)
    process_events_for_duration(0.3)
    assert not workflow.enabled

    items = tree.find_row(workflow.uid).menu_items()
    entry = items[1]
    assert not isinstance(entry, CheckMenuItem)
    label, activate = entry
    assert label == "Enable Workflow"
    activate()
    process_events_for_duration(0.3)

    assert workflow.enabled is True


@pytest.mark.ui
def test_adding_a_step_updates_workflow_properties(app_and_window):
    from rayforge.core.step import Step

    _app, win = app_and_window
    workflow = win.doc_editor.doc.setups[0].workflows[0]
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
    layer = win.doc_editor.doc.setups[0]
    bar = win.sidebar.tree.workflow_bar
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
    workflow = win.doc_editor.doc.setups[0].workflows[0]
    second = Step(typelabel="Engrave", name="Second")
    workflow.add_step(second)
    win.sidebar.select_item(workflow)
    process_events_for_duration(0.3)

    workflow.set_steps(list(reversed(workflow.steps)))
    process_events_for_duration(0.3)

    assert win._sidebar_item is workflow
    assert win.item_revealer.get_reveal_child()
    assert win.sidebar.tree.selected_uids == {workflow.uid}


@pytest.mark.ui
def test_empty_canvas_selection_keeps_the_sidebar_workflow(app_and_window):
    _app, win = app_and_window
    workflow = win.doc_editor.doc.setups[0].workflows[0]
    win.sidebar.select_item(workflow)
    process_events_for_duration(0.3)

    win.surface.selection_changed.send(
        win.surface, elements=[], active_element=None
    )
    process_events_for_duration(0.2)

    assert win._sidebar_item is workflow
    assert win.item_revealer.get_reveal_child()
    assert win.sidebar.tree.selected_uids == {workflow.uid}


@pytest.mark.ui
def test_tree_context_menu_actions_fire(app_and_window):
    from rayforge.doceditor.tree.node import CheckMenuItem, show_row_menu

    _app, win = app_and_window
    row = next(iter(win.sidebar.tree.rows()))
    events = []
    popover = show_row_menu(
        row,
        [
            ("First", lambda: events.append(1)),
            CheckMenuItem("Toggle", lambda: events.append(2), True),
        ],
    )
    process_events_for_duration(0.2)

    popover.activate_action("row.item-0", None)
    process_events_for_duration(0.3)
    popover.activate_action("row.item-1", None)
    process_events_for_duration(0.3)

    popover.popdown()
    assert events == [1, 2]


@pytest.mark.ui
def test_stock_is_drawn_only_once(app_and_window):
    from raygeo.geo import Geometry

    from rayforge.core.stock import StockItem
    from rayforge.core.stock_asset import StockAsset
    from rayforge.ui_gtk.canvas2d.elements.document import DocumentElement
    from rayforge.ui_gtk.canvas2d.elements.stock import StockElement

    _app, win = app_and_window
    asset = StockAsset(name="Stock", geometry=Geometry())
    win.doc_editor.doc.add_asset(asset)
    item = StockItem(stock_asset_uid=asset.uid, name="Stock")
    win.doc_editor.doc.add_child(item)
    process_events_for_duration(0.3)

    elements = list(win.surface.find_by_type(StockElement))
    assert len(elements) == 1
    stock_element = elements[0]
    assert stock_element.parent is win.surface.root
    layer_element = next(iter(win.surface.find_by_type(DocumentElement)))
    root_children = win.surface.root.children
    assert root_children.index(stock_element) < root_children.index(
        layer_element
    )


@pytest.mark.ui
def test_workflow_eye_toggle_hides_canvas_ops(app_and_window):
    from rayforge.ui_gtk.canvas2d.elements.step import StepElement
    from rayforge.ui_gtk.canvas2d.elements.workpiece import (
        WorkPieceElement,
    )

    _app, win = app_and_window
    doc = win.doc_editor.doc
    workflow = doc.workflows[0]
    step = workflow.steps[0]
    doc.add_child(WorkPiece("Part"))
    process_events_for_duration(0.3)
    tree = win.sidebar.tree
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

    # Disabling a workflow hides its ops just like toggling its eye.
    workflow.set_visible(True)
    workflow.set_enabled(False)
    process_events_for_duration(0.2)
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


@pytest.mark.ui
def test_staging_send_reports_the_upload_and_clears_the_text(
    app_and_window, monkeypatch
):
    """A print-queue device gives no sign of its own once the job is
    through: the transfer shows in the status line and its completion
    is reported."""
    _app, win = app_and_window
    machine = get_context().config.machine
    assert machine is not None
    monkeypatch.setattr(
        Machine,
        "requires_manual_start",
        PropertyMock(return_value=True),
    )

    win._on_job_started(win.machine_cmd)
    assert win.machine_selector._activity == "Transferring job…"

    win._on_job_result(
        win.machine_cmd,
        kind=JobKind.SEND,
        outcome=JobOutcome.COMPLETED,
        machine=machine,
    )
    process_events_for_duration(0.2)

    assert win.machine_selector._activity is None
    titles = [toast.get_title() for toast in win._active_toasts]
    assert any(machine.name in title for title in titles)
    assert any("control panel" in title for title in titles)


@pytest.mark.ui
def test_a_normal_send_reports_nothing_extra(app_and_window):
    """Controllers that start the job themselves need no handover note."""
    _app, win = app_and_window
    machine = get_context().config.machine
    assert machine is not None
    assert machine.requires_manual_start is False

    win._on_job_result(
        win.machine_cmd,
        kind=JobKind.SEND,
        outcome=JobOutcome.COMPLETED,
        machine=machine,
    )
    process_events_for_duration(0.2)

    assert win._active_toasts == []


@pytest.mark.ui
def test_framing_a_staging_device_reports_no_handover(
    app_and_window, monkeypatch
):
    """Framing is a send too, but a frame upload is not a printable job."""
    _app, win = app_and_window
    machine = get_context().config.machine
    assert machine is not None
    monkeypatch.setattr(
        Machine,
        "requires_manual_start",
        PropertyMock(return_value=True),
    )

    win._on_job_result(
        win.machine_cmd,
        kind=JobKind.FRAME,
        outcome=JobOutcome.COMPLETED,
        machine=machine,
    )
    process_events_for_duration(0.2)

    assert win._active_toasts == []
