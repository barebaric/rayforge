"""UI tests for the Operations tree interactions."""

import pytest
from gi.repository import Pango

from rayforge.core.doc import Doc
from rayforge.core.layer import Layer
from rayforge.core.step import Step
from rayforge.core.workflow import Workflow
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.add_workflow_button import WorkflowBar
from rayforge.doceditor.tree.operations_tree import OperationsTree


def _make_tree() -> tuple[OperationsTree, Layer]:
    layer = Layer("Layer")
    layer.add_child(Workflow("Second Workflow"))
    first = WorkPiece("First")
    second = WorkPiece("Second")
    layer.add_child(first)
    layer.add_child(second)
    doc = Doc()
    doc.set_children([])
    doc.add_layer(layer)
    tree = OperationsTree()
    tree.set_doc(doc)
    return tree, layer


@pytest.mark.ui
def test_eye_toggle_hides_the_workflow(ui_context_initializer):
    tree, layer = _make_tree()
    workflow = layer.workflows[0]
    events = []

    def on_toggled(sender, workflow, visible):
        events.append((workflow, visible))

    tree.visibility_toggled.connect(on_toggled, weak=False)
    row = tree.find_row(workflow.uid)
    assert row is not None
    tree.on_eye_toggled(row.spec)

    assert events == [(workflow, False)]


@pytest.mark.ui
def test_disabled_workflow_is_struck_through(ui_context_initializer):
    tree, layer = _make_tree()
    workflow = layer.workflows[0]

    workflow.set_enabled(False)

    row = tree.find_row(workflow.uid)
    assert row is not None
    assert row.spec.disabled
    assert row.has_css_class("rf-workflow-disabled")

    workflow.set_visible(False)

    row = tree.find_row(workflow.uid)
    assert row is not None
    assert row.spec.disabled
    assert not row.spec.on
    assert row.has_css_class("rf-workflow-disabled")

    workflow.set_visible(True)

    row = tree.find_row(workflow.uid)
    assert row is not None
    assert row.spec.disabled
    assert row.spec.on

    workflow.set_enabled(True)

    row = tree.find_row(workflow.uid)
    assert row is not None
    assert not row.has_css_class("rf-workflow-disabled")


@pytest.mark.ui
def test_workflow_row_shows_an_ellipsized_step_subtitle(
    ui_context_initializer,
):
    tree, layer = _make_tree()
    workflow = layer.workflows[0]
    workflow.add_step(Step(typelabel="Contour", name="Contour inner"))
    workflow.add_step(Step(typelabel="Engrave", name="Engrave"))

    row = tree.find_row(workflow.uid)

    assert row is not None
    assert row.spec.subtitle == "Contour inner, Engrave"
    assert row._subtitle_label is not None
    assert row._subtitle_label.get_ellipsize() == Pango.EllipsizeMode.END


@pytest.mark.ui
def test_workflow_menu_starts_with_settings_and_enable_toggle(
    ui_context_initializer,
):
    tree, layer = _make_tree()
    workflow = layer.workflows[0]
    settings = []
    enabled_calls = []

    def on_settings(sender, workflow):
        settings.append(workflow)

    def on_enabled(sender, workflow, enabled):
        enabled_calls.append((workflow, enabled))

    tree.workflow_settings_requested.connect(on_settings, weak=False)
    tree.workflow_enabled_toggled.connect(on_enabled, weak=False)
    items = tree._workflow_menu_items(workflow)

    assert items[0][0].startswith("Workflow Settings")
    assert items[1][0] == "Disable Workflow"
    items[0][1]()
    items[1][1]()

    assert settings == [workflow]
    assert enabled_calls == [(workflow, False)]


@pytest.mark.ui
def test_double_click_opens_workflow_settings(ui_context_initializer):
    tree, layer = _make_tree()
    workflow = layer.workflows[0]
    events = []

    def on_settings(sender, workflow):
        events.append(workflow)

    tree.workflow_settings_requested.connect(on_settings, weak=False)
    row = tree.find_row(workflow.uid)
    assert row is not None

    row._on_clicked(None, 1, 0, 0)
    row._on_clicked(None, 2, 0, 0)

    assert events == [workflow]


@pytest.mark.ui
def test_workflow_drop_reorders_workflows(ui_context_initializer):
    tree, layer = _make_tree()
    first, second = layer.workflows
    events = []

    def on_reorder(sender, layer, workflows):
        events.append((layer, workflows))

    tree.workflow_reorder_requested.connect(on_reorder, weak=False)
    source = tree.find_row(first.uid)
    target = tree.find_row(second.uid)
    assert source is not None and target is not None

    tree._on_workflow_drop(None, source, 0, 10, target)

    assert events == [(layer, [second, first])]


@pytest.mark.ui
def test_workflows_start_expanded_and_steps_collapsed(ui_context_initializer):
    tree, layer = _make_tree()
    workflow = layer.workflows[0]
    step = Step(typelabel="Contour")
    workflow.add_step(step)

    rows = list(tree.rows())
    workflow_row = next(r for r in rows if r.spec.uid == workflow.uid)
    step_row = next(r for r in rows if r.spec.uid == step.uid)

    assert workflow_row.spec.expanded is True
    assert step_row.spec.expanded is False
    assert not any(r.spec.kind == "part" for r in rows)


@pytest.mark.ui
def test_collapsing_a_workflow_hides_its_steps(ui_context_initializer):
    tree, layer = _make_tree()
    workflow = layer.workflows[0]
    step = Step(typelabel="Contour")
    workflow.add_step(step)

    row = tree.find_row(workflow.uid)
    assert row is not None
    tree.on_twisty_toggled(row.spec)

    assert tree.find_row(step.uid) is None


@pytest.mark.ui
def test_workflow_expands_to_step_rows(ui_context_initializer):
    tree, layer = _make_tree()
    workflow = layer.workflows[0]
    workflow.add_step(Step(typelabel="Contour", name="Cut"))
    workflow.add_step(Step(typelabel="Engrave", name="Engrave"))
    tree.expand(workflow.uid)

    step_rows = [r for r in tree.rows() if r.spec.kind == "step"]

    assert [r.spec.label for r in step_rows] == ["Cut", "Engrave"]
    assert step_rows[0].spec.icon == "cut-symbolic"


@pytest.mark.ui
def test_unscoped_step_lists_all_parts(ui_context_initializer):
    tree, layer = _make_tree()
    workflow = layer.workflows[0]
    step = Step(typelabel="Contour")
    workflow.add_step(step)
    tree.expand(workflow.uid)
    tree.expand(step.uid)

    part_rows = [r for r in tree.rows() if r.spec.kind == "part"]

    assert [r.spec.label for r in part_rows] == ["First", "Second"]
    assert all(r.spec.icon == "model-symbolic" for r in part_rows)


@pytest.mark.ui
def test_step_menu_deletes_the_step(ui_context_initializer):
    tree, layer = _make_tree()
    workflow = layer.workflows[0]
    step = Step(typelabel="Contour")
    workflow.add_step(step)
    tree.expand(workflow.uid)
    events = []

    def on_delete(sender, step):
        events.append(step)

    tree.step_delete_requested.connect(on_delete, weak=False)
    row = tree.find_row(step.uid)
    assert row is not None
    items = tree._step_menu_items(step)

    assert [label for label, _callback in items] == [
        "Step Settings…",
        "Rename",
        "Delete",
    ]
    items[-1][1]()

    assert events == [step]


@pytest.mark.ui
def test_step_menu_opens_the_settings(ui_context_initializer):
    tree, layer = _make_tree()
    workflow = layer.workflows[0]
    step = Step(typelabel="Contour")
    workflow.add_step(step)
    events = []

    def on_settings(sender, step):
        events.append(step)

    tree.step_settings_requested.connect(on_settings, weak=False)
    items = tree._step_menu_items(step)

    assert items[0][0].startswith("Step Settings")
    items[0][1]()

    assert events == [step]


@pytest.mark.ui
def test_double_click_opens_step_settings(ui_context_initializer):
    tree, layer = _make_tree()
    workflow = layer.workflows[0]
    step = Step(typelabel="Contour")
    workflow.add_step(step)
    events = []

    def on_settings(sender, step):
        events.append(step)

    tree.step_settings_requested.connect(on_settings, weak=False)
    row = tree.find_row(step.uid)
    assert row is not None

    row._on_clicked(None, 1, 0, 0)
    row._on_clicked(None, 2, 0, 0)

    assert events == [step]


@pytest.mark.ui
def test_scoped_step_lists_only_its_parts(ui_context_initializer):
    tree, layer = _make_tree()
    workflow = layer.workflows[0]
    first, _second = workflow.workpieces
    step = Step(typelabel="Contour")
    step.set_workpiece_uids([first.uid])
    workflow.add_step(step)
    tree.expand(workflow.uid)
    tree.expand(step.uid)

    part_rows = [r for r in tree.rows() if r.spec.kind == "part"]

    assert [r.spec.label for r in part_rows] == [first.name]
    assert part_rows[0].spec.icon == "model-symbolic"


@pytest.mark.ui
def test_part_drop_reorders_parts(ui_context_initializer):
    tree, layer = _make_tree()
    workflow = layer.workflows[0]
    first, second = workflow.workpieces
    step = Step(typelabel="Contour")
    step.set_workpiece_uids([first.uid, second.uid])
    workflow.add_step(step)
    tree.expand(workflow.uid)
    tree.expand(step.uid)
    events = []

    def on_parts(sender, workflow, workpiece_uids):
        events.append((workflow, workpiece_uids))

    tree.workflow_parts_changed.connect(on_parts, weak=False)
    source = tree.find_row(first.uid)
    target = tree.find_row(second.uid)
    assert source is not None and target is not None

    tree._on_part_drop(None, source, 0, 10, target)

    assert events == [(workflow, [second.uid, first.uid])]


@pytest.mark.ui
def test_shows_a_separator_before_each_layer(ui_context_initializer):
    tree, _layer = _make_tree()
    assert tree._doc is not None
    tree._doc.add_layer(Layer("Second"))

    separators = [
        row.spec.label
        for row in tree.rows()
        if row.spec.kind == "layer-separator"
    ]
    assert separators == ["Layer", "Second"]

    for row in tree.rows():
        if row.spec.kind != "layer-separator":
            continue
        assert not row.get_selectable()
        assert not row.get_activatable()
        assert not row.get_can_focus()
        assert not row.get_focusable()
        assert not row.get_focus_on_click()


@pytest.mark.ui
def test_workflow_bar_offers_three_colors_and_custom(ui_context_initializer):
    bar = WorkflowBar()
    events = []

    def on_requested(sender, color):
        events.append(color)

    bar.workflow_requested.connect(on_requested, weak=False)
    assert len(bar.quick_colors) == 3
    first = bar.quick_colors[0]
    swatch = bar._colors_box.get_first_child()
    assert swatch is not None

    swatch.emit("clicked")
    assert events == [first]

    bar.set_used_colors(set(bar.quick_colors))
    assert set(bar.quick_colors).isdisjoint({first})
