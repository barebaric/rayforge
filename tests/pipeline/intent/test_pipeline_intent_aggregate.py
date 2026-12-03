"""
Tests for :mod:`rayforge.pipeline.intent_builder`.

These tests build a small :class:`~rayforge.core.doc.Doc` with a
single step (and two workpieces) and verify the keys, version tokens,
and the position-sensitive folding rule.
"""

from raygeo.geo import Geometry
from raygeo.pipeline.stage import StageSpec

from rayforge.core.doc import Doc
from rayforge.core.workpiece import WorkPiece
from rayforge.pipeline.intent.keys import (
    job_key,
    step_key,
    steprun_key,
    workpiece_key,
)
from rayforge.pipeline.intent_builder import IntentBuilder
from tests.pipeline.intent.helpers import _make_doc, _TestStep

# ----------------------------------------------------------------------
# Aggregate tokens
# ----------------------------------------------------------------------


def test_step_aggregate_token_changes_on_step_param_change(isolated_machine):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    before = IntentBuilder(machine=isolated_machine).build(doc)
    step.cut_speed = 2222
    after = IntentBuilder(machine=isolated_machine).build(doc)

    sk = step_key(step.uid)
    before_t = next(n.version_token for n in before if n.key == sk)
    after_t = next(n.version_token for n in after if n.key == sk)
    assert before_t != after_t


def test_step_aggregate_token_changes_on_upstream_token_change(
    isolated_machine,
):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    before = IntentBuilder(machine=isolated_machine).build(doc)
    wp1.updated.send(wp1)  # bump upstream compute token
    after = IntentBuilder(machine=isolated_machine).build(doc)

    sk = step_key(step.uid)
    before_t = next(n.version_token for n in before if n.key == sk)
    after_t = next(n.version_token for n in after if n.key == sk)
    assert before_t != after_t


def test_step_aggregate_token_changes_on_per_step_transformer_change(
    isolated_machine,
):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    before = IntentBuilder(machine=isolated_machine).build(doc)
    step.per_step_transformers_dicts.append(
        {"name": "Smooth", "enabled": True}
    )
    after = IntentBuilder(machine=isolated_machine).build(doc)

    sk = step_key(step.uid)
    before_t = next(n.version_token for n in before if n.key == sk)
    after_t = next(n.version_token for n in after if n.key == sk)
    assert before_t != after_t


def test_job_token_changes_on_step_param_change(isolated_machine):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    before = IntentBuilder(machine=isolated_machine).build(doc)
    step.cut_speed = 7777
    after = IntentBuilder(machine=isolated_machine).build(doc)

    jk = job_key()
    before_t = next(n.version_token for n in before if n.key == jk)
    after_t = next(n.version_token for n in after if n.key == jk)
    assert before_t != after_t


def test_step_aggregate_carries_workpiece_placement(
    contour_step_class, test_machine_and_config
):
    """The step aggregate's AggregateInput must carry the workpiece's
    world placement (translation + rotation, scale normalised) and the
    workpiece's physical size as target_dimensions."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")

    geo = Geometry()
    geo.move_to(0.0, 0.0)
    geo.line_to(10.0, 0.0)
    geo.line_to(10.0, 10.0)
    geo.line_to(0.0, 10.0)
    geo.close_path()

    wp = WorkPiece(name="rect")
    wp._edited_boundaries = geo
    wp.set_size(50.0, 30.0)
    wp.pos = 10.0, 20.0
    doc = _make_doc(step, wp)

    nodes = IntentBuilder(machine=machine, generation_id=1).build(doc)
    sk = step_key(step.uid)
    step_node = next(n for n in nodes if n.key == sk)
    assert isinstance(step_node.stage, StageSpec.Aggregate)
    group = step_node.stage.spec.groups[0]
    inp = group.inputs[0]
    assert inp.source_key == workpiece_key(wp.uid, step.uid)
    assert inp.target_dimensions == (50.0, 30.0)

    # Placement matrix should carry the translation (10, 20) but not
    # the absolute scale (scale normalised to 1).
    tx = inp.placement_matrix[0][3]
    ty = inp.placement_matrix[1][3]
    assert (tx, ty) == (10.0, 20.0)
    sx = inp.placement_matrix[0][0]
    sy = inp.placement_matrix[1][1]
    assert abs(sx - 1.0) < 1e-9
    assert abs(abs(sy) - 1.0) < 1e-9


def test_step_aggregate_machine_params_from_machine(
    contour_step_class, test_machine_and_config
):
    """The step aggregate's MachineParams is populated from the
    resolved machine so the aggregate's time estimate is correct."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    wp = WorkPiece(name="wp")
    doc = _make_doc(step, wp)

    nodes = IntentBuilder(machine=machine).build(doc)
    sk = step_key(step.uid)
    step_node = next(n for n in nodes if n.key == sk)
    mp = step_node.stage.spec.machine
    assert mp.default_feed_rate == float(machine.max_cut_speed)
    assert mp.default_rapid_rate == float(machine.max_travel_speed)
    assert mp.acceleration == float(machine.acceleration)


def test_job_aggregate_has_layer_and_job_markers(
    contour_step_class, test_machine_and_config
):
    """The job aggregate wraps layers with LayerStart/End and the whole
    job with JobStart/End."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    wp = WorkPiece(name="wp")
    doc = _make_doc(step, wp)

    nodes = IntentBuilder(machine=machine).build(doc)
    job_node = next(n for n in nodes if n.key == job_key())
    assert isinstance(job_node.stage, StageSpec.Aggregate)
    spec = job_node.stage.spec
    assert len(spec.wrap_start) == 1
    assert len(spec.wrap_end) == 1
    # One group per layer (single layer here).
    assert len(spec.groups) == 1
    group = spec.groups[0]
    assert len(group.start_markers) == 1
    assert len(group.end_markers) == 1


def test_simple_partwise_job_order(isolated_machine):
    """A simple partwise workflow interleaves steps per target."""
    from rayforge.core.workflow_types import SimplePartwiseWorkflow

    doc = Doc()
    setup = doc.setups[0]
    workflow = SimplePartwiseWorkflow("W")
    workflow.setup_uid = setup.uid
    first = WorkPiece(name="first")
    second = WorkPiece(name="second")
    step_a = _TestStep(name="a")
    step_b = _TestStep(name="b")
    workflow.set_target_uids([first.uid, second.uid])
    workflow.add_step(step_a)
    workflow.add_step(step_b)
    doc.set_children([setup, workflow, first, second])

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    job = next(n for n in nodes if n.key == job_key())
    keys = [inp.source_key for inp in job.stage.spec.groups[0].inputs]

    assert keys == [
        steprun_key(step_a.uid, 0),
        steprun_key(step_b.uid, 0),
        steprun_key(step_a.uid, 1),
        steprun_key(step_b.uid, 1),
    ]
