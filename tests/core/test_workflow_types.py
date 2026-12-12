"""Tests for the concrete workflow classes.

A workflow class answers one question: in what order do the steps run,
and for which parts. These check that answer for each of them, and that
converting between them keeps the work rather than losing it.
"""

import inspect

import pytest

from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.import_spec import ImportSpec
from rayforge.core.source_asset_segment import SourceAssetSegment
from rayforge.core.step import Step
from rayforge.core.step_target import StepTarget
from rayforge.core.vectorization_spec import PassthroughSpec
from rayforge.core.workflow import (
    BUILTIN_WORKFLOWS,
    DEFAULT_WORKFLOW,
    Workflow,
    WorkflowByPart,
    WorkflowByStep,
    default_workflow,
)
from rayforge.core.workflow_registry import workflow_registry
from rayforge.core.workpiece import WorkPiece


class CommandStep(Step):
    """A step that runs once instead of per part."""

    needs_workpieces = False

    def __init__(self, name: str | None = None):
        super().__init__(typelabel="Command", name=name)


@pytest.fixture
def doc():
    """A document with two parts and no workflows of its own."""
    doc = Doc()
    doc.set_children([doc.setups[0]])
    return doc


def _workflow(doc, cls, *part_names):
    """A workflow of *cls* whose targets are the named workpieces.

    The parts are added to the document first: ``add_step`` adopts every
    part of the document for a workflow that has no targets yet, which
    is how a first step is born with work to do.
    """
    for name in part_names:
        doc.add_child(WorkPiece(name))
    workflow = cls("W")
    workflow.setup_uid = doc.setups[0].uid
    doc.add_child(workflow)
    return workflow


def _plan(workflow) -> list[tuple[str, list[str]]]:
    return [
        (step.name, [part.name for part in parts])
        for step, parts in workflow.execution_plan()
    ]


def test_the_base_workflow_is_abstract():
    """Only a concrete class defines the order a run visits its work."""
    assert inspect.isabstract(Workflow)


def test_the_default_is_the_stepwise_class():
    """A new document runs step by step, the pipeline's own order."""
    assert DEFAULT_WORKFLOW is WorkflowByStep
    assert isinstance(default_workflow("W"), WorkflowByStep)


def test_every_workflow_class_is_registered():
    """The chooser reads the registry, so all of them must be in it."""
    assert set(BUILTIN_WORKFLOWS) == {WorkflowByStep, WorkflowByPart}
    for cls in BUILTIN_WORKFLOWS:
        assert workflow_registry.get(cls.__name__) is cls


def test_by_step_runs_each_step_over_all_parts(doc):
    """Step-major: every part goes through a step before the next."""
    workflow = _workflow(doc, WorkflowByStep, "A", "B")
    for name in ("S1", "S2"):
        workflow.add_step(Step(typelabel="Contour", name=name))

    assert _plan(workflow) == [
        ("S1", ["A", "B"]),
        ("S2", ["A", "B"]),
    ]


def test_by_part_runs_all_steps_over_each_part(doc):
    """Part by Part: one part is finished before the next starts."""
    workflow = _workflow(doc, WorkflowByPart, "A", "B")
    for name in ("S1", "S2"):
        workflow.add_step(Step(typelabel="Contour", name=name))

    assert _plan(workflow) == [
        ("S1", ["A"]),
        ("S2", ["A"]),
        ("S1", ["B"]),
        ("S2", ["B"]),
    ]


def test_by_step_lets_a_step_name_its_own_parts(doc):
    """A step can be scoped to a subset of the workflow's parts."""
    workflow = _workflow(doc, WorkflowByStep, "A", "B")
    first = Step(typelabel="Contour", name="S1")
    first.set_target_uids([wp.uid for wp in doc.all_workpieces])
    second = Step(typelabel="Contour", name="S2")
    second.set_target_uids([doc.all_workpieces[0].uid])
    workflow.add_step(first)
    workflow.add_step(second)

    assert _plan(workflow) == [
        ("S1", ["A", "B"]),
        ("S2", ["A"]),
    ]


def test_by_part_runs_a_target_through_its_own_steps(doc):
    """A target runs the steps naming it, not every step."""
    workflow = _workflow(doc, WorkflowByPart, "A", "B")
    parts = doc.all_workpieces
    first = Step(typelabel="Contour", name="S1")
    second = Step(typelabel="Contour", name="S2")
    workflow.add_step(first, target_uid=parts[0].uid)
    workflow.add_step(second, target_uid=parts[1].uid)

    assert _plan(workflow) == [
        ("S1", ["A"]),
        ("S2", ["B"]),
    ]


def test_a_new_step_runs_for_every_part_of_its_workflow(doc):
    """A step added without targets takes the workflow's own."""
    workflow = _workflow(doc, WorkflowByStep, "A", "B")
    step = Step(typelabel="Contour", name="S")
    workflow.add_step(step)

    assert step.target_uids == [wp.uid for wp in doc.all_workpieces]


def test_a_step_can_be_scoped_to_one_of_the_workflows_parts(doc):
    """A step's target list is its own, so one can cover a subset."""
    workflow = _workflow(doc, WorkflowByStep, "A", "B")
    parts = doc.all_workpieces
    step = Step(typelabel="Contour", name="S")
    step.set_target_uids([parts[0].uid])
    workflow.add_step(step)

    assert _plan(workflow) == [("S", ["A"])]


def test_a_geometry_less_step_runs_once_in_a_part_by_part_workflow(doc):
    """A step with no parts has no place among the target runs."""
    workflow = _workflow(doc, WorkflowByPart, "A")
    command = CommandStep(name="Home")
    workflow.add_step(command)
    workflow.add_step(Step(typelabel="Contour", name="Cut"))

    assert _plan(workflow) == [
        ("Home", []),
        ("Cut", ["A"]),
    ]


def test_a_workflow_without_a_type_is_rejected():
    """The schema migration owns backward compatibility, not the model."""
    data = WorkflowByStep("W").to_dict()
    data.pop("workflow_type")

    with pytest.raises(ValueError):
        Workflow.from_dict(data)


def test_an_unknown_workflow_type_keeps_its_name(doc):
    """A newer file opens and the unknown name survives a save."""
    data = WorkflowByPart("W").to_dict()
    data["workflow_type"] = "SomeFutureWorkflow"

    loaded = Workflow.from_dict(data)

    assert type(loaded) is not WorkflowByStep
    assert loaded.extra["workflow_type"] == "SomeFutureWorkflow"
    assert loaded.to_dict()["workflow_type"] == "SomeFutureWorkflow"


def test_an_unknown_workflow_type_calls_itself_unknown(doc):
    """The tree must not present the fallback class as the default one."""
    data = WorkflowByStep("W").to_dict()
    data["workflow_type"] = "SomeFutureWorkflow"

    loaded = Workflow.from_dict(data)

    assert loaded.TYPELABEL != WorkflowByStep.TYPELABEL
    assert loaded.TYPE_ICON != WorkflowByStep.TYPE_ICON
    assert loaded.DESCRIPTION


def test_converting_drops_an_unknown_type_name(doc):
    """A conversion makes the workflow the class it was converted to."""
    data = WorkflowByPart("W").to_dict()
    data["workflow_type"] = "SomeFutureWorkflow"
    loaded = Workflow.from_dict(data)
    loaded.add_step(Step(typelabel="Contour", name="S"))

    converted = WorkflowByStep.from_workflow(loaded)

    assert "workflow_type" not in converted.extra
    assert converted.to_dict()["workflow_type"] == "WorkflowByStep"


@pytest.mark.parametrize("cls", BUILTIN_WORKFLOWS)
def test_every_workflow_class_warns_when_it_changes_the_run_order(cls):
    """Converting either way can regroup the work, so both warn."""
    assert cls.conversion_warnings()


def test_each_workflow_class_round_trips_through_its_own_type(doc):
    """Saving and loading keeps the class rather than the base one."""
    for cls in BUILTIN_WORKFLOWS:
        loaded = Workflow.from_dict(cls("W").to_dict())
        assert type(loaded) is cls


@pytest.mark.parametrize("cls", BUILTIN_WORKFLOWS)
def test_targets_are_kept_on_the_steps(cls):
    """No workflow class keeps a target list of its own."""
    doc = Doc()
    doc.set_children([doc.setups[0]])
    part = WorkPiece("A")
    doc.add_child(part)
    workflow = cls("W")
    doc.add_child(workflow)
    step = Step(typelabel="Contour", name="S")
    workflow.add_step(step)

    assert step.target_uids == [part.uid]
    assert workflow.target_uids == [part.uid]
    data = workflow.to_dict()
    assert "target_uids" not in data
    assert data["children"][0]["targets"] == [{"uid": part.uid}]


def test_converting_to_part_by_part_keeps_the_work(doc):
    """Conversion changes the order, not which steps exist."""
    source = _workflow(doc, WorkflowByStep, "A", "B")
    source.add_step(Step(typelabel="Contour", name="S1"))
    source.add_step(Step(typelabel="Contour", name="S2"))

    converted = WorkflowByPart.from_workflow(source)
    converted.setup_uid = doc.setups[0].uid
    doc.add_child(converted)

    assert [step.name for step in converted.steps] == ["S1", "S2"]
    assert _plan(converted) == [
        ("S1", ["A"]),
        ("S2", ["A"]),
        ("S1", ["B"]),
        ("S2", ["B"]),
    ]
    assert source.steps, "the source must be left untouched"


def test_converting_to_by_part_keeps_step_subsets(doc):
    """A step keeps the targets it names, so its parts stay limited."""
    source = _workflow(doc, WorkflowByStep, "A", "B")
    step = Step(typelabel="Contour", name="S")
    step.set_target_uids([wp.uid for wp in doc.all_workpieces])
    source.add_step(step)

    converted = WorkflowByPart.from_workflow(source)
    converted.setup_uid = doc.setups[0].uid
    doc.add_child(converted)

    assert len(converted.steps) == 1
    assert converted.steps[0].target_uids == [
        wp.uid for wp in doc.all_workpieces
    ]
    assert _plan(converted) == [
        ("S", ["A"]),
        ("S", ["B"]),
    ]


def test_a_step_runs_only_the_current_targets_parts(doc):
    """A step naming two groups does not drag one part into both runs."""
    group_a = Group("A")
    group_b = Group("B")
    doc.add_child(group_a)
    doc.add_child(group_b)
    part_a = WorkPiece("a")
    part_b = WorkPiece("b")
    group_a.add_child(part_a)
    group_b.add_child(part_b)

    workflow = _workflow(doc, WorkflowByPart)
    step = Step(typelabel="Contour", name="S")
    step.set_target_uids([group_a.uid, group_b.uid])
    workflow.add_step(step)

    assert workflow.target_uids == [group_a.uid, group_b.uid]
    assert _plan(workflow) == [
        ("S", ["a"]),
        ("S", ["b"]),
    ]


def test_a_step_that_names_no_target_of_its_own_runs_for_all(doc):
    """A step added to an empty Part by Part workflow covers every target."""
    workflow = _workflow(doc, WorkflowByPart, "A", "B")
    workflow.add_step(Step(typelabel="Contour", name="S"))

    assert _plan(workflow) == [
        ("S", ["A"]),
        ("S", ["B"]),
    ]


def _layer_part(name: str, layer_id: str) -> WorkPiece:
    part = WorkPiece(name)
    part.source_segment = SourceAssetSegment(
        source_asset_uid="asset",
        import_spec=ImportSpec(PassthroughSpec()),
        layer_id=layer_id,
    )
    return part


def _block(doc: Doc, name: str) -> Group:
    """A group holding one part per source layer, like an imported block."""
    group = Group(name)
    doc.add_child(group)
    for layer in ("name", "inside", "outside"):
        group.add_child(_layer_part(f"{name}-{layer}", layer))
    return group


def test_scoped_group_targets_run_each_layer_inside_its_part(doc):
    """A block is one target; each step runs its own layer in that block."""
    block1 = _block(doc, "block1")
    block2 = _block(doc, "block2")
    workflow = _workflow(doc, WorkflowByPart)
    for layer, label in (
        ("name", "Engrave"),
        ("inside", "Contour Inside"),
        ("outside", "Contour Outside"),
    ):
        step = Step(typelabel="Contour", name=label)
        step.set_targets(
            [
                StepTarget(block1.uid, (layer,)),
                StepTarget(block2.uid, (layer,)),
            ]
        )
        workflow.add_step(step)

    assert _plan(workflow) == [
        ("Engrave", ["block1-name"]),
        ("Contour Inside", ["block1-inside"]),
        ("Contour Outside", ["block1-outside"]),
        ("Engrave", ["block2-name"]),
        ("Contour Inside", ["block2-inside"]),
        ("Contour Outside", ["block2-outside"]),
    ]


def test_a_scope_with_no_matching_layer_runs_nothing(doc):
    """A scoped target that selects no part contributes no run."""
    group = _block(doc, "block")
    workflow = _workflow(doc, WorkflowByPart)
    step = Step(typelabel="Contour", name="Missing")
    step.set_targets([StepTarget(group.uid, ("not-a-layer",))])
    workflow.add_step(step)

    assert _plan(workflow) == []
