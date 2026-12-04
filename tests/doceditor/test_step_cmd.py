import pytest

from rayforge import config as config_module
from rayforge.context import get_context
from rayforge.core.doc import Doc
from rayforge.core.recipe import Recipe
from rayforge.core.step import Step
from rayforge.core.workflow import Workflow
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.step_cmd import StepCmd


@pytest.fixture
def step_cmd(doc_editor):
    """Provides a StepCmd instance."""
    return StepCmd(doc_editor)


def test_initialize_default_steps_uses_the_current_document(doc_editor):
    """Default steps go to the document that is active after a swap."""
    new_doc = Doc()
    doc_editor.set_doc(new_doc)
    workflow = new_doc.workflows[0]
    assert not workflow.steps

    doc_editor.step.initialize_default_steps()

    assert [step.typelabel for step in workflow.steps] == ["Contour"]


def test_set_step_param(step_cmd):
    """Test setting a step parameter."""
    target_dict = {}
    key = "test_key"
    new_value = "test_value"
    name = "Test Command"

    step_cmd.set_step_param(target_dict, key, new_value, name)

    assert target_dict[key] == new_value


def test_delete_step(step_cmd, doc_editor):
    """Deleting a step is undoable."""
    workflow = doc_editor.doc.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    workflow.add_step(step)

    step_cmd.delete_step(step)

    assert step not in workflow.steps

    doc_editor.history_manager.undo()
    assert workflow.steps == [step]

    doc_editor.history_manager.redo()
    assert step not in workflow.steps


def test_set_step_workpieces_is_undoable(step_cmd, doc_editor):
    workflow = doc_editor.doc.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    workflow.add_step(step)

    step_cmd.set_step_workpieces(step, ["part-a", "part-b"])

    assert step.workpiece_uids == ["part-a", "part-b"]

    doc_editor.history_manager.undo()
    assert step.workpiece_uids == []

    doc_editor.history_manager.redo()
    assert step.workpiece_uids == ["part-a", "part-b"]


def test_set_step_workpieces_deduplicates(step_cmd, doc_editor):
    workflow = doc_editor.doc.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    workflow.add_step(step)

    step_cmd.set_step_workpieces(step, ["part-a", "part-a"])

    assert step.workpiece_uids == ["part-a"]


def test_assign_workpiece_to_first_step(step_cmd, doc_editor):
    """A new part joins the first step of the first workflow."""
    workflow = doc_editor.doc.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    workflow.add_step(step)
    workpiece = WorkPiece(name="Sketch")

    step_cmd.assign_workpiece_to_first_step(workpiece)

    assert step.workpiece_uids == [workpiece.uid]

    doc_editor.history_manager.undo()
    assert step.workpiece_uids == []


def test_assign_workpiece_keeps_existing_parts(step_cmd, doc_editor):
    """Already assigned parts keep their place in the step's list."""
    workflow = doc_editor.doc.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    step.set_workpiece_uids(["part-a"])
    workflow.add_step(step)
    workpiece = WorkPiece(name="Sketch")

    step_cmd.assign_workpiece_to_first_step(workpiece)

    assert step.workpiece_uids == ["part-a", workpiece.uid]


def test_assign_workpiece_uses_first_workflow_only(step_cmd, doc_editor):
    """Later workflows do not receive the new part."""
    doc = doc_editor.doc
    first_workflow = doc.workflows[0]
    first_step = Step(typelabel="Contour", name="Cut")
    first_workflow.add_step(first_step)

    second_workflow = Workflow("Workflow 2")
    second_step = Step(typelabel="Contour", name="Cut 2")
    second_workflow.add_step(second_step)
    doc.add_child(second_workflow)

    workpiece = WorkPiece(name="Sketch")

    step_cmd.assign_workpiece_to_first_step(workpiece)

    assert first_step.workpiece_uids == [workpiece.uid]
    assert second_step.workpiece_uids == []


def test_assign_workpiece_without_steps_is_noop(step_cmd, doc_editor):
    """A workflow without steps leaves the new part unassigned."""
    doc = doc_editor.doc
    assert doc.workflows[0].steps == []
    workpiece = WorkPiece(name="Sketch")

    step_cmd.assign_workpiece_to_first_step(workpiece)

    assert not doc_editor.history_manager.can_undo()


def test_assign_workpiece_without_workflows_is_noop(step_cmd, doc_editor):
    """A document without workflows leaves the new part unassigned."""
    doc_editor.doc.set_children([])
    workpiece = WorkPiece(name="Sketch")

    step_cmd.assign_workpiece_to_first_step(workpiece)

    assert not doc_editor.history_manager.can_undo()


def test_set_step_param_no_change(step_cmd):
    """Test that setting the same value does nothing."""
    target_dict = {"test_key": "test_value"}
    key = "test_key"
    new_value = "test_value"
    name = "Test Command"

    step_cmd.set_step_param(target_dict, key, new_value, name)

    assert target_dict[key] == new_value


def test_set_step_param_float_tolerance(step_cmd):
    """Test that setting a float value within tolerance does nothing."""
    target_dict = {"test_key": 1.0}
    key = "test_key"
    new_value = 1.0000001  # Within 1e-6 tolerance
    name = "Test Command"

    step_cmd.set_step_param(target_dict, key, new_value, name)

    assert target_dict[key] == 1.0


class PowerStep(Step):
    """A Step subclass owning one setter-less recipe key."""

    power: float

    @classmethod
    def recipe_keys(cls) -> tuple[str, ...]:
        return ("cut_speed", "power")


@pytest.fixture
def isolated_recipe_mgr(doc_editor, monkeypatch, tmp_path):
    """Point the context's recipe manager at a temp directory."""
    monkeypatch.setattr(
        config_module, "USER_RECIPES_DIR", tmp_path / "recipes"
    )
    get_context()._recipe_mgr = None
    return doc_editor.context.recipe_mgr


def test_apply_best_recipe_to_step_gates_and_uses_setters(
    step_cmd, isolated_recipe_mgr
):
    """Settings are gated through recipe_keys and applied via setters."""
    isolated_recipe_mgr.add_recipe(
        Recipe(
            name="Test Recipe",
            setting_dicts=[
                {"name": "cut_speed", "value": 750.7, "recipe_apply": True},
                {"name": "power", "value": 0.9, "recipe_apply": True},
                {"name": "travel_speed", "value": 1, "recipe_apply": True},
                {"name": "__class__", "value": "X", "recipe_apply": True},
                {"name": "_hidden", "value": 5, "recipe_apply": True},
            ],
        )
    )

    step = PowerStep(typelabel="Test", name="Test")
    step_cmd.apply_best_recipe_to_step(step)

    # cut_speed goes through the base Step setter (int coercion).
    assert step.cut_speed == 750
    # power has no setter, so it is assigned directly.
    assert step.power == 0.9
    # Not owned by PowerStep, dunder and private names: untouched.
    assert step.travel_speed == 5000
    assert step.__class__ is PowerStep
    assert not hasattr(step, "_hidden")
    assert step.applied_recipe_uid is not None


def test_apply_recipe_transformers_skips_undeclared_keys(step_cmd):
    """Only param keys the step's transformer dict declares are written."""
    step = PowerStep(typelabel="Test", name="Test")
    step.per_workpiece_transformers_dicts = [
        {"name": "CropTransformer", "enabled": True, "offset": 0.5}
    ]
    recipe = Recipe(
        transformer_dicts=[
            {
                "name": "CropTransformer",
                "recipe_apply": True,
                "enabled": False,
                "offset": 2.0,
                "foreign_key": 99,
            }
        ]
    )

    step_cmd._apply_recipe_transformers_to_step(step, recipe)

    (d,) = step.per_workpiece_transformers_dicts
    assert d["enabled"] is False
    assert d["offset"] == 2.0
    assert "foreign_key" not in d


def test_set_recipe_value_ignores_unknown_keys():
    """Direct calls with non-recipe keys are no-ops."""
    step = PowerStep(typelabel="Test", name="Test")
    step.set_recipe_value("__class__", "X")
    step.set_recipe_value("_hidden", 5)
    step.set_recipe_value("travel_speed", 1)

    assert step.__class__ is PowerStep
    assert not hasattr(step, "_hidden")
    assert step.travel_speed == 5000


def test_set_recipe_value_prefers_setter():
    """Valid keys apply via the setter when present, else assignment."""
    step = PowerStep(typelabel="Test", name="Test")
    step.set_recipe_value("cut_speed", 750.7)
    assert step.cut_speed == 750  # coerced by set_cut_speed

    step.set_recipe_value("power", 0.9)
    assert step.power == 0.9


def _step_named(name: str) -> Step:
    step = Step(typelabel="Contour", name=name)
    step.set_workpiece_uids([])
    return step


def test_move_step_to_another_workflow(step_cmd, doc_editor):
    """A dragged step leaves its workflow and joins the target."""
    doc = doc_editor.doc
    source = doc.workflows[0]
    target = Workflow("Target")
    target.setup_uid = doc.setups[0].uid
    doc.add_child(target)
    step = _step_named("Moved")
    source.add_step(step)

    step_cmd.move_step(step, target, None)

    assert step in target.steps
    assert step not in source.steps
    assert step.parent is target

    doc.history_manager.undo()
    assert step in source.steps
    assert step not in target.steps


def test_move_step_before_another_step(step_cmd, doc_editor):
    """Dropping on the upper half of a step inserts before it."""
    doc = doc_editor.doc
    workflow = doc.workflows[0]
    first = _step_named("First")
    second = _step_named("Second")
    moved = _step_named("Moved")
    workflow.add_step(first)
    workflow.add_step(second)
    workflow.add_step(moved)

    step_cmd.move_step(moved, workflow, first)

    assert [s.name for s in workflow.steps] == ["Moved", "First", "Second"]


def test_move_step_appends_without_an_anchor(step_cmd, doc_editor):
    doc = doc_editor.doc
    workflow = doc.workflows[0]
    first = _step_named("First")
    moved = _step_named("Moved")
    workflow.add_step(first)
    workflow.add_step(moved)

    step_cmd.move_step(moved, workflow, None)

    assert [s.name for s in workflow.steps] == ["First", "Moved"]
