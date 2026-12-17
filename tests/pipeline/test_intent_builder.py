"""
Tests for :mod:`rayforge.pipeline.intent_builder`.

These tests build a small :class:`~rayforge.core.doc.Doc` with a
single step (and two workpieces) and verify the keys, version tokens,
and the position-sensitive folding rule.
"""

import pytest
from raygeo.cnc.execution.intent import create_intent_from_nodes
from raygeo.cnc.execution.specs import (
    EncodeSpec,
    MachineTransformSpec,
)
from raygeo.pipeline.stage import StageSpec

from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.setup import Setup
from rayforge.core.workflow import WorkflowByPart
from rayforge.core.workpiece import WorkPiece
from rayforge.machine.models.machine_panel import PanelOrientation
from rayforge.pipeline.intent.keys import (
    job_encode_key,
    job_key,
    job_machinexform_key,
    step_key,
    workpiece_key,
)
from rayforge.pipeline.intent.validation import (
    UnsupportedRotaryPanelOrientationError,
)
from rayforge.pipeline.intent_builder import IntentBuilder
from tests.pipeline.intent.helpers import _make_doc, _TestStep

# ----------------------------------------------------------------------
# Key stability
# ----------------------------------------------------------------------


def test_builds_one_node_per_workpiece_plus_step_and_job(isolated_machine):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    wp2 = WorkPiece(name="wp2")
    doc = _make_doc(step, wp1, wp2)

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    keys = [n.key for n in nodes]
    assert workpiece_key(wp1.uid, step.uid) in keys
    assert workpiece_key(wp2.uid, step.uid) in keys
    assert step_key(step.uid) in keys
    assert job_key() in keys
    assert job_machinexform_key() in keys
    assert job_encode_key() in keys
    assert len(keys) == 6


def test_step_with_workpiece_filter_only_applies_to_listed_workpieces(
    isolated_machine,
):
    """A step with a workpiece filter (e.g. material test) must not be
    applied to the other workpieces in its layer."""
    step = _TestStep(name="s1")
    step.target_uids = ["wp-gen"]
    wp_gen = WorkPiece(name="wp-gen")
    wp_gen.uid = "wp-gen"
    wp_other = WorkPiece(name="wp-other")
    doc = _make_doc(step, wp_gen, wp_other)

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    keys = [n.key for n in nodes]
    assert workpiece_key("wp-gen", step.uid) in keys
    assert workpiece_key("wp-other", step.uid) not in keys


def test_step_with_missing_filtered_workpiece_emits_no_nodes(
    isolated_machine,
):
    """When a step's filter matches no workpiece in the layer, the step
    emits no workpiece or step aggregate nodes."""
    step = _TestStep(name="s1")
    step.target_uids = ["wp-gone"]
    doc = _make_doc(step, WorkPiece(name="wp-other"))

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    keys = [n.key for n in nodes]
    assert step_key(step.uid) not in keys
    assert job_key() not in keys


def test_keys_are_stable_across_rebuilds(isolated_machine):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    n1 = IntentBuilder(machine=isolated_machine).build(doc)
    n2 = IntentBuilder(machine=isolated_machine).build(doc)
    assert [n.key for n in n1] == [n.key for n in n2]


def test_part_by_part_runs_a_step_once_per_target(isolated_machine):
    """A Part by Part workflow runs each step once per target, in order."""
    doc = Doc()
    workflow = WorkflowByPart("Partwise")
    workflow.setup_uid = doc.setups[0].uid
    doc.add_child(workflow)
    wp1 = WorkPiece(name="wp1")
    wp2 = WorkPiece(name="wp2")
    doc.add_child(wp1)
    doc.add_child(wp2)
    step = _TestStep(name="s1")
    step.set_target_uids([wp1.uid, wp2.uid])
    workflow.add_step(step)

    nodes = IntentBuilder(machine=isolated_machine).build(doc)

    run_keys = [step_key(step.uid, 0), step_key(step.uid, 1)]
    step_nodes = [n for n in nodes if n.key in run_keys]
    assert [n.key for n in step_nodes] == run_keys
    run_parts = [
        [
            inp.source_key
            for group in node.stage.spec.groups
            for inp in group.inputs
        ]
        for node in step_nodes
    ]
    assert run_parts == [
        [workpiece_key(wp1.uid, step.uid)],
        [workpiece_key(wp2.uid, step.uid)],
    ]

    job_node = next(n for n in nodes if n.key == job_key())
    job_inputs = [
        inp.source_key
        for group in job_node.stage.spec.groups
        for inp in group.inputs
    ]
    assert job_inputs == run_keys

    # The parts share one compute node; only the step runs are separate.
    keys = [n.key for n in nodes]
    assert keys.count(workpiece_key(wp1.uid, step.uid)) == 1
    assert keys.count(workpiece_key(wp2.uid, step.uid)) == 1


def test_rotary_layer_rejects_rotated_panel(isolated_machine):
    """Rotary uses its own cylindrical coordinate space, not the
    rotated flat-bed presentation."""
    doc = _make_doc(_TestStep(name="s1"), WorkPiece(name="wp"))
    doc.setups[0].set_rotary_enabled(True)
    isolated_machine.set_panel_orientation(PanelOrientation.ROTATED_RIGHT)

    with pytest.raises(
        UnsupportedRotaryPanelOrientationError,
        match="Rotary setups require the Native panel orientation",
    ):
        IntentBuilder(machine=isolated_machine).build(doc)


# ----------------------------------------------------------------------
# Visibility / structural filtering
# ----------------------------------------------------------------------


def test_hidden_steps_still_run(isolated_machine):
    """Hiding a step does not remove its work from the job.

    Visibility is a display concern; ``enabled`` decides whether a
    step produces output.
    """
    step = _TestStep(name="s1")
    step.visible = False
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    keys = [n.key for n in nodes]

    assert workpiece_key(wp1.uid, step.uid) in keys
    assert step_key(step.uid) in keys
    assert job_key() in keys


def test_disabled_steps_excluded(isolated_machine):
    step = _TestStep(name="s1")
    step.enabled = False
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    keys = [n.key for n in nodes]

    assert workpiece_key(wp1.uid, step.uid) not in keys
    assert step_key(step.uid) not in keys
    assert job_key() not in keys


def test_layers_without_workpieces_skipped_for_compute(isolated_machine):
    step = _TestStep(name="s1")
    doc = Doc()
    layer = doc.setups[0]
    workflow = layer.workflows[0]
    assert workflow is not None
    workflow.add_child(step)
    # No workpieces added.

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    keys = [n.key for n in nodes]
    assert step_key(step.uid) not in keys
    assert workpiece_key("any", step.uid) not in keys
    assert job_key() not in keys


def test_second_layer_without_skips_affect_existing(isolated_machine):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    layer2 = Setup(name="empty")
    doc.add_child(layer2)
    layer2.add_child(WorkPiece(name="wp2"))

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    keys = [n.key for n in nodes]
    # Only one step aggregate node and one job node.
    assert keys.count(step_key(step.uid)) == 1
    assert keys.count(job_key()) == 1


# ----------------------------------------------------------------------
# Generation ID and stage payload
# ----------------------------------------------------------------------


def test_generation_id_propagated_to_nodes(isolated_machine):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    nodes = IntentBuilder(machine=isolated_machine, generation_id=42).build(
        doc
    )
    assert all(n.generation_id == 42 for n in nodes)


def test_stage_payload_is_valid_raygeo_stagespec(isolated_machine):
    """The IntentBuilder's stage payloads must be real raygeo StageSpec
    instances so ``create_intent_from_nodes`` accepts them."""
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    nodes = IntentBuilder(machine=isolated_machine).build(doc)

    # All stages must be valid raygeo stage payloads.
    valid_stages = (
        StageSpec.Compute,
        StageSpec.Aggregate,
        MachineTransformSpec,
        EncodeSpec,
    )
    for n in nodes:
        assert isinstance(n.stage, valid_stages)

    # create_intent_from_nodes must succeed (validates the StageSpec).
    intent = create_intent_from_nodes(nodes)
    assert intent is not None
    assert intent.step_count == 4  # machine-aware compute + aggregate stages


def test_stage_wpspec_for_workpiece_node_is_compute(isolated_machine):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    wp_node = next(
        n for n in nodes if n.key == workpiece_key(wp1.uid, step.uid)
    )
    assert isinstance(wp_node.stage, StageSpec.Compute)


def test_stage_step_node_is_aggregate(isolated_machine):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    st_node = next(n for n in nodes if n.key == step_key(step.uid))
    assert isinstance(st_node.stage, StageSpec.Aggregate)


def test_stage_job_node_is_aggregate(isolated_machine):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    job_node = next(n for n in nodes if n.key == job_key())
    assert isinstance(job_node.stage, StageSpec.Aggregate)


def test_a_group_target_reaches_every_part_inside_it(isolated_machine):
    """Assigning the group must run the same work as its parts.

    The group uid stands for its members, so a step that targets one
    builds a compute node per member, not one for the group.
    """
    step = _TestStep(name="s1")
    wp_a = WorkPiece(name="a")
    wp_a.uid = "wp-a"
    wp_b = WorkPiece(name="b")
    wp_b.uid = "wp-b"
    group = Group("g")
    group.uid = "group-1"
    doc = _make_doc(step, wp_a, wp_b)
    doc.add_child(group)
    group.add_child(wp_a)
    group.add_child(wp_b)
    step.set_target_uids(["group-1"])

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    keys = [n.key for n in nodes]

    assert workpiece_key("wp-a", step.uid) in keys
    assert workpiece_key("wp-b", step.uid) in keys
    assert step_key(step.uid) in keys


def test_a_group_and_its_parts_do_not_double_the_nodes(isolated_machine):
    """The same part reached two ways is still computed once."""
    step = _TestStep(name="s1")
    wp_a = WorkPiece(name="a")
    wp_a.uid = "wp-a"
    wp_b = WorkPiece(name="b")
    wp_b.uid = "wp-b"
    group = Group("g")
    group.uid = "group-1"
    doc = _make_doc(step, wp_a, wp_b)
    doc.add_child(group)
    group.add_child(wp_a)
    group.add_child(wp_b)
    step.set_target_uids(["group-1", "wp-a"])

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    keys = [n.key for n in nodes]

    assert keys.count(workpiece_key("wp-a", step.uid)) == 1
    assert keys.count(workpiece_key("wp-b", step.uid)) == 1
