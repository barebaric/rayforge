"""
Tests for :mod:`rayforge.pipeline.intent_builder`.

These tests build a small :class:`~rayforge.core.doc.Doc` with a
single step (and two workpieces) and verify the keys, version tokens,
and the position-sensitive folding rule.
"""

import pytest
from raygeo.geo import Geometry, Matrix
from raygeo.ops.assembly import Assembler
from raygeo.ops.assembly.contour import ContourSelection, ContourSpec
from raygeo.ops.transform.bidir_scan_offset import BidirScanOffsetSpec
from raygeo.ops.transform.tabs import TabsSpec
from raygeo.ops.types import CommandType
from raygeo.pipeline.execute import execute_stages
from raygeo.pipeline.stage import StageSpec

from rayforge.core.doc import Doc
from rayforge.core.image_edit import ImageEditStep
from rayforge.core.step import Step
from rayforge.core.step_operates_on import StepOperatesOn
from rayforge.core.stock import StockItem
from rayforge.core.stock_asset import StockAsset
from rayforge.core.tab import Tab
from rayforge.core.workpiece import WorkPiece
from rayforge.machine.models.laser import LaserHead
from rayforge.machine.models.machine import Machine
from rayforge.pipeline.intent.keys import (
    job_key,
    step_key,
    workpiece_key,
)
from rayforge.pipeline.intent_builder import IntentBuilder
from tests.pipeline.intent.helpers import _make_doc, _TestStep

# ----------------------------------------------------------------------
# Token stability
# ----------------------------------------------------------------------


def test_version_tokens_stable_across_rebuilds(isolated_machine):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    n1 = IntentBuilder(machine=isolated_machine).build(doc)
    n2 = IntentBuilder(machine=isolated_machine).build(doc)
    tokens_1 = {n.key: n.version_token for n in n1}
    tokens_2 = {n.key: n.version_token for n in n2}
    assert tokens_1 == tokens_2
    for t in tokens_1.values():
        assert isinstance(t, int)
        assert t > 0


def test_compute_token_changes_on_geometry_revision_bump(isolated_machine):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    before = IntentBuilder(machine=isolated_machine).build(doc)
    wp1.updated.send(wp1)  # bumps geometry_revision
    after = IntentBuilder(machine=isolated_machine).build(doc)

    wpk = workpiece_key(wp1.uid, step.uid)
    before_t = next(n.version_token for n in before if n.key == wpk)
    after_t = next(n.version_token for n in after if n.key == wpk)
    assert before_t != after_t


def test_compute_token_changes_on_step_param_change(isolated_machine):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    before = IntentBuilder(machine=isolated_machine).build(doc)
    step.cut_speed = 999
    after = IntentBuilder(machine=isolated_machine).build(doc)

    wpk = workpiece_key(wp1.uid, step.uid)
    before_t = next(n.version_token for n in before if n.key == wpk)
    after_t = next(n.version_token for n in after if n.key == wpk)
    assert before_t != after_t


def test_compute_token_changes_on_workpiece_transformer_change(
    isolated_machine,
):
    step = _TestStep(name="s1")
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    before = IntentBuilder(machine=isolated_machine).build(doc)
    step.per_workpiece_transformers_dicts.append(
        {"name": "Optimize", "enabled": True}
    )
    after = IntentBuilder(machine=isolated_machine).build(doc)

    wpk = workpiece_key(wp1.uid, step.uid)
    before_t = next(n.version_token for n in before if n.key == wpk)
    after_t = next(n.version_token for n in after if n.key == wpk)
    assert before_t != after_t


# ----------------------------------------------------------------------
# POSITION_SENSITIVE folding
# ----------------------------------------------------------------------


def test_transform_revision_omitted_when_not_position_sensitive(
    isolated_machine,
):
    """
    A pure move must NOT change the workpiece compute token when the
    step is not position-sensitive.
    """
    step = _TestStep(name="s1", position_sensitive=False)
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    before = IntentBuilder(machine=isolated_machine).build(doc)
    wp1.transform_changed.send(wp1, old_matrix=wp1.matrix)
    assert wp1.geometry_revision == 0
    assert wp1.transform_revision == 1
    after = IntentBuilder(machine=isolated_machine).build(doc)

    wpk = workpiece_key(wp1.uid, step.uid)
    before_t = next(n.version_token for n in before if n.key == wpk)
    after_t = next(n.version_token for n in after if n.key == wpk)
    assert before_t == after_t


def test_transform_revision_folded_when_position_sensitive(isolated_machine):
    """
    When the step is position-sensitive a move must change the workpiece
    compute token.
    """
    step = _TestStep(name="s1", position_sensitive=True)
    wp1 = WorkPiece(name="wp1")
    doc = _make_doc(step, wp1)

    before = IntentBuilder(machine=isolated_machine).build(doc)
    wp1.transform_changed.send(wp1, old_matrix=wp1.matrix)
    assert wp1.transform_revision == 1
    after = IntentBuilder(machine=isolated_machine).build(doc)

    wpk = workpiece_key(wp1.uid, step.uid)
    before_t = next(n.version_token for n in before if n.key == wpk)
    after_t = next(n.version_token for n in after if n.key == wpk)
    assert before_t != after_t


# ----------------------------------------------------------------------
# Contour compute spec wiring (B2)
# ----------------------------------------------------------------------


def test_contour_workpiece_node_uses_contour_spec(
    contour_step_class, test_machine_and_config
):
    """Contour workpiece compute nodes must carry a ContourSpec assembler
    populated from the step's resolved assembler kwargs and machine
    defaults."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    wp = WorkPiece(name="wp")
    doc = _make_doc(step, wp)

    nodes = IntentBuilder(machine=machine).build(doc)
    wpk = workpiece_key(wp.uid, step.uid)
    wp_node = next(n for n in nodes if n.key == wpk)
    assert isinstance(wp_node.stage, StageSpec.Compute)
    payload = wp_node.stage.params
    assert isinstance(payload.assembler, Assembler)
    assert isinstance(payload.assembler.spec, ContourSpec)


def test_contour_spec_reflects_step_params(
    contour_step_class, test_machine_and_config
):
    """Changing the step's ``cut_side`` is reflected in the ContourSpec
    and in the compute version token."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    step.cut_side = "outside"
    step.offset_mm = 0.5
    step.offset_y_mm = 0.5
    wp = WorkPiece(name="wp")
    doc = _make_doc(step, wp)

    nodes = IntentBuilder(machine=machine).build(doc)
    wpk = workpiece_key(wp.uid, step.uid)
    wp_node = next(n for n in nodes if n.key == wpk)
    spec = wp_node.stage.params.assembler.spec
    assert spec.cut_side == "outside"
    assert spec.offset_mm == 0.5

    # The compute token must change when the contour params change.
    step.cut_side = "inside"
    after = IntentBuilder(machine=machine).build(doc)
    after_t = next(n.version_token for n in after if n.key == wpk)
    assert after_t != wp_node.version_token


def test_contour_spec_reflects_operates_on(
    contour_step_class, test_machine_and_config
):
    """The step's contour selection reaches ContourSpec and the token."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    wp = WorkPiece(name="wp")
    doc = _make_doc(step, wp)

    before = IntentBuilder(machine=machine).build(doc)
    wpk = workpiece_key(wp.uid, step.uid)
    before_node = next(n for n in before if n.key == wpk)

    step.set_operates_on(StepOperatesOn.NESTED | StepOperatesOn.OPEN)
    after = IntentBuilder(machine=machine).build(doc)
    after_node = next(n for n in after if n.key == wpk)

    spec = after_node.stage.params.assembler.spec
    assert spec.operates_on == (
        ContourSelection.NESTED | ContourSelection.OPEN
    )
    assert after_node.version_token != before_node.version_token


def test_compute_token_changes_on_machine_arc_tolerance(
    contour_step_class, test_machine_and_config
):
    """A machine-level default (arc_tolerance) folds into the compute
    token via the resolved assembler kwargs, so a machine swap
    invalidates contour workpiece caches."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    wp = WorkPiece(name="wp")
    doc = _make_doc(step, wp)

    before = IntentBuilder(machine=machine).build(doc)
    wpk = workpiece_key(wp.uid, step.uid)

    machine.arc_tolerance = 0.25
    after = IntentBuilder(machine=machine).build(doc)
    before_t = next(n.version_token for n in before if n.key == wpk)
    after_t = next(n.version_token for n in after if n.key == wpk)
    assert before_t != after_t


def _square_workpiece_with_tab(name: str = "wp") -> WorkPiece:
    geo = Geometry()
    geo.move_to(0.0, 0.0)
    geo.line_to(1.0, 0.0)
    geo.line_to(1.0, 1.0)
    geo.line_to(0.0, 1.0)
    geo.line_to(0.0, 0.0)
    wp = WorkPiece(name=name)
    wp._edited_boundaries = geo
    wp.set_size(40.0, 20.0)
    wp.tabs = [Tab(width=6.0, segment_index=1, pos=0.5)]
    return wp


def _tabs_spec(nodes, wp: WorkPiece, step: Step) -> TabsSpec:
    wp_node = next(
        n for n in nodes if n.key == workpiece_key(wp.uid, step.uid)
    )
    return next(
        t for t in wp_node.stage.params.transformers if isinstance(t, TabsSpec)
    )


def test_tab_power_reaches_tabs_spec(
    contour_step_class, test_machine_and_config
):
    """The step's power and tab_power must be forwarded to the
    TabsSpec, so tabs are cut at reduced power instead of being
    skipped entirely (issue #667)."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    step.set_power(0.8)
    step.set_tab_power(0.7)
    wp = _square_workpiece_with_tab()
    doc = _make_doc(step, wp)

    nodes = IntentBuilder(machine=machine).build(doc)
    spec = _tabs_spec(nodes, wp, step)

    assert spec.tab_power == 0.7
    assert spec.original_power == 0.8
    assert len(spec.clips) == 1
    clip_x, clip_y, clip_width = spec.clips[0]
    assert clip_x == pytest.approx(20.0)
    assert clip_y == pytest.approx(0.0)
    assert clip_width == 6.0


def test_zero_tab_power_reaches_tabs_spec(
    contour_step_class, test_machine_and_config
):
    """With tab power at 0% the TabsSpec still carries the values, so
    the tab falls back to the gap (skip) mode."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    step.set_power(0.8)
    wp = _square_workpiece_with_tab()
    doc = _make_doc(step, wp)

    nodes = IntentBuilder(machine=machine).build(doc)
    spec = _tabs_spec(nodes, wp, step)

    assert spec.tab_power == 0.0
    assert spec.original_power == 0.8


def test_tab_power_change_invalidates_compute_token(
    contour_step_class, test_machine_and_config
):
    """Changing the step's tab_power must change the compute token so
    the cached toolpath is regenerated."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    wp = _square_workpiece_with_tab()
    doc = _make_doc(step, wp)
    wpk = workpiece_key(wp.uid, step.uid)

    before = IntentBuilder(machine=machine).build(doc)
    before_t = next(n.version_token for n in before if n.key == wpk)

    step.set_tab_power(0.5)
    after = IntentBuilder(machine=machine).build(doc)
    after_t = next(n.version_token for n in after if n.key == wpk)
    assert before_t != after_t


def test_base_step_offers_no_process_settings_to_transformers():
    """The generic step offers only the motion value every step has.

    Process attributes (power, tab power, scan offset, ...) belong to
    domain step types; the base must not invent them, or a transformer
    attached to an unrelated step type would silently pick up a default
    it never configured.
    """
    settings = Step(typelabel="Test").transformer_settings()
    assert settings == {"cut_speed": 500}


def test_laser_step_offers_its_power_to_transformers(
    contour_step_class, test_machine_and_config
):
    """A laser step contributes its own power values so TabOpsTransformer
    can burn tabs at reduced power without the pipeline knowing about
    laser concepts."""
    _machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    step.set_power(0.8)
    step.set_tab_power(0.7)

    settings = step.transformer_settings()
    assert settings["power"] == pytest.approx(0.8)
    assert settings["tab_power"] == pytest.approx(0.7)
    assert settings["cut_speed"] == step.cut_speed


def test_tab_power_applied_to_ops_end_to_end(
    contour_step_class, test_machine_and_config
):
    """Full pipeline: with tab power above zero the ops keep cutting
    through the tab at reduced power instead of skipping it."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    step.set_power(1.0)
    step.set_tab_power(0.7)
    wp = _square_workpiece_with_tab()
    doc = _make_doc(step, wp)

    nodes = IntentBuilder(machine=machine, generation_id=1).build(doc)
    completed = []
    execute_stages(nodes, on_completed=completed.append)

    ops_node = next(
        c
        for c in completed
        if c.key == workpiece_key(wp.uid, step.uid)
        and not c.error
        and c.output is not None
    )
    ops = ops_node.output.ops
    powers = [
        ops.power(i)
        for i in range(ops.len())
        if ops.command_type(i) == CommandType.SET_POWER
    ]
    assert 0.7 in powers, powers


def test_compute_token_changes_on_laser_power_change(
    contour_step_class, test_machine_and_config
):
    """Changing the machine's laser optical power invalidates the
    compute cache.

    The burn fluence model scales with ``max_power_watts``; without
    folding it into the compute token, the pipeline would keep serving
    the pre-change burn until an unrelated edit (e.g. a workpiece
    resize) bumped the token.
    """
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    wp = WorkPiece(name="wp")
    doc = _make_doc(step, wp)

    laser = next(h for h in machine.heads if isinstance(h, LaserHead))
    before = IntentBuilder(machine=machine).build(doc)
    wpk = workpiece_key(wp.uid, step.uid)
    before_t = next(n.version_token for n in before if n.key == wpk)

    laser.max_power_watts = 55.0
    after = IntentBuilder(machine=machine).build(doc)
    after_t = next(n.version_token for n in after if n.key == wpk)
    assert before_t != after_t


def test_contour_compute_node_executes_through_raygeo(
    contour_step_class, test_machine_and_config
):
    """The contour compute stage built by IntentBuilder must run end-to-end
    through ``execute_stages`` and produce a non-empty Ops output."""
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
    doc = _make_doc(step, wp)

    nodes = IntentBuilder(machine=machine, generation_id=1).build(doc)
    wpk = workpiece_key(wp.uid, step.uid)
    sk = step_key(step.uid)

    completed = []

    def on_completed(node):
        completed.append(node)

    execute_stages(nodes, on_completed)

    wp_result = next(c for c in completed if c.key == wpk)
    assert wp_result.error is None, wp_result.error
    assert wp_result.output is not None
    assert wp_result.output.ops.len() > 0

    # The step aggregate must also run and concatenate the workpiece
    # ops with placement + workpiece start/end markers.
    step_result = next(c for c in completed if c.key == sk)
    assert step_result.error is None, step_result.error
    assert step_result.output is not None
    assert step_result.output.ops.len() >= wp_result.output.ops.len()


# ----------------------------------------------------------------------
# Post-process transformer wiring (regression: raster ops too small,
# overscan missing, post-processors had no effect on Raster)
# ----------------------------------------------------------------------


def test_contour_workpiece_node_carries_per_workpiece_transformers(
    contour_step_class, test_machine_and_config
):
    """Per-workpiece transformer dicts must be resolved into typed
    Rust specs and attached to the workpiece compute node's
    ComputePayload so that the Rust compute stage applies them after
    assembly."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    wp = WorkPiece(name="wp")
    wp.set_size(10.0, 10.0)
    doc = _make_doc(step, wp)

    # The default contour step ships with several per-workpiece
    # transformers (Optimize, LeadInOut, Tabs, ...). At least one
    # must be wired.
    assert len(step.per_workpiece_transformers_dicts) > 0

    nodes = IntentBuilder(machine=machine).build(doc)
    wpk = workpiece_key(wp.uid, step.uid)
    wp_node = next(n for n in nodes if n.key == wpk)
    assert isinstance(wp_node.stage, StageSpec.Compute)
    payload = wp_node.stage.params
    assert len(payload.transformers) > 0


def test_step_aggregate_carries_per_step_transformers(
    contour_step_class, test_machine_and_config
):
    """Per-step transformer dicts must be resolved into typed Rust
    specs and attached to the step aggregate's AggregateSpec so that
    the Rust aggregate stage applies them after concatenation."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    wp = WorkPiece(name="wp")
    wp.set_size(10.0, 10.0)
    doc = _make_doc(step, wp)

    # The default contour step ships with per-step transformers
    # (Optimize, MultiPass).
    assert len(step.per_step_transformers_dicts) > 0

    nodes = IntentBuilder(machine=machine).build(doc)
    sk = step_key(step.uid)
    step_node = next(n for n in nodes if n.key == sk)
    assert isinstance(step_node.stage, StageSpec.Aggregate)
    spec = step_node.stage.spec
    assert len(spec.transformers) > 0


def test_disabled_per_workpiece_transformer_not_wired(
    contour_step_class, test_machine_and_config
):
    """A transformer dict with ``enabled=False`` must be skipped."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    # Disable every per-workpiece transformer.
    for t in step.per_workpiece_transformers_dicts:
        t["enabled"] = False
    wp = WorkPiece(name="wp")
    wp.set_size(10.0, 10.0)
    doc = _make_doc(step, wp)

    nodes = IntentBuilder(machine=machine).build(doc)
    wpk = workpiece_key(wp.uid, step.uid)
    wp_node = next(n for n in nodes if n.key == wpk)
    payload = wp_node.stage.params
    assert payload.transformers == []


def _bidir_offset_spec(machine, step) -> BidirScanOffsetSpec:
    wp = WorkPiece(name="wp")
    wp.set_size(10.0, 10.0)
    doc = _make_doc(step, wp)
    nodes = IntentBuilder(machine=machine).build(doc)
    wpk = workpiece_key(wp.uid, step.uid)
    wp_node = next(n for n in nodes if n.key == wpk)
    specs = [
        t
        for t in wp_node.stage.params.transformers
        if isinstance(t, BidirScanOffsetSpec)
    ]
    assert len(specs) == 1
    return specs[0]


def test_engrave_step_bidir_offset_reaches_transformer(
    engrave_step_class, test_machine_and_config
):
    """The per-step bidirectional scan offset must arrive in the
    BidirScanOffset spec of the workpiece compute node."""
    machine, context = test_machine_and_config
    step = engrave_step_class.create(context, name="engrave")
    step.bidir_x_offset_mm = 0.3

    assert _bidir_offset_spec(machine, step).offset_mm == pytest.approx(0.3)


def test_engrave_step_falls_back_to_machine_offset_table(
    engrave_step_class, test_machine_and_config
):
    """Without a per-step offset the machine's speed table decides,
    interpolated at the step's engrave speed."""
    machine, context = test_machine_and_config
    machine.set_bidir_offset_table([(1000, 0.1), (3000, 0.3)])
    step = engrave_step_class.create(context, name="engrave")
    step.bidir_x_offset_mm = 0.0
    step.cut_speed = 2000

    assert _bidir_offset_spec(machine, step).offset_mm == pytest.approx(0.2)


def test_bidir_offset_changes_invalidate_the_compute_node(
    engrave_step_class, test_machine_and_config
):
    """The offset is applied inside the compute stage, so changing it
    on the step or in the machine table must change the node token."""
    machine, context = test_machine_and_config
    step = engrave_step_class.create(context, name="engrave")
    step.cut_speed = 2000
    wp = WorkPiece(name="wp")
    wp.set_size(10.0, 10.0)
    doc = _make_doc(step, wp)
    wpk = workpiece_key(wp.uid, step.uid)

    def token():
        nodes = IntentBuilder(machine=machine).build(doc)
        return next(n for n in nodes if n.key == wpk).version_token

    base = token()
    step.bidir_x_offset_mm = 0.2
    with_step_offset = token()
    step.bidir_x_offset_mm = 0.0
    machine.set_bidir_offset_table([(1000, 0.1), (3000, 0.3)])
    with_table = token()

    assert len({base, with_step_offset, with_table}) == 3


# ----------------------------------------------------------------------
# Workpiece-move cache invalidation (regression: 3D canvas stale)
# ----------------------------------------------------------------------


def test_step_aggregate_token_changes_on_workpiece_move(
    contour_step_class, test_machine_and_config
):
    """A pure position change (no geometry_revision bump) must
    invalidate the step aggregate cache because the aggregate applies
    the workpiece placement matrix to the (possibly cached) workpiece
    compute output. If the token did not change, the cached aggregate
    would be reused with the old placement baked in and the 3D canvas
    would display a stale position."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    wp = WorkPiece(name="wp")
    wp.set_size(50.0, 30.0)
    doc = _make_doc(step, wp)

    before = IntentBuilder(machine=machine).build(doc)
    sk = step_key(step.uid)
    before_t = next(n.version_token for n in before if n.key == sk)

    # Pure move — bumps transform_revision but not geometry_revision.
    wp.pos = 100.0, 100.0
    assert wp.geometry_revision == 0
    after = IntentBuilder(machine=machine).build(doc)
    after_t = next(n.version_token for n in after if n.key == sk)
    assert before_t != after_t


def test_job_token_changes_on_workpiece_move(
    contour_step_class, test_machine_and_config
):
    """The job aggregate token folds in the step aggregate tokens, so
    a workpiece move must propagate through to the job/encode cache
    too. Without this, the encoded G-code shown in the 3D canvas
    would be the pre-move output."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    wp = WorkPiece(name="wp")
    wp.set_size(50.0, 30.0)
    doc = _make_doc(step, wp)

    before = IntentBuilder(machine=machine).build(doc)
    jk = job_key()
    before_t = next(n.version_token for n in before if n.key == jk)

    wp.pos = 25.0, 25.0
    after = IntentBuilder(machine=machine).build(doc)
    after_t = next(n.version_token for n in after if n.key == jk)
    assert before_t != after_t


def test_raster_compute_token_changes_on_workpiece_move(
    engrave_step_class, test_machine_and_config
):
    """The raster assembler bakes ``workpiece.bbox`` into its output
    via ``offset_x_mm`` / ``offset_y_mm``, so a position change must
    invalidate the workpiece compute cache. Otherwise the cached
    workpiece-local-but-offset ops would be re-displaced by the
    aggregate's new placement matrix and land at the wrong world
    position."""
    machine, context = test_machine_and_config
    step = engrave_step_class.create(context, name="engrave")
    wp = WorkPiece(name="wp")
    wp.set_size(20.0, 20.0)
    doc = _make_doc(step, wp)

    before = IntentBuilder(machine=machine).build(doc)
    wpk = workpiece_key(wp.uid, step.uid)
    before_t = next(n.version_token for n in before if n.key == wpk)

    wp.pos = 50.0, 50.0
    after = IntentBuilder(machine=machine).build(doc)
    after_t = next(n.version_token for n in after if n.key == wpk)
    assert before_t != after_t


def test_raster_step_is_position_sensitive(engrave_step_class):
    """EngraveStep.assemble's RasterSpec uses ``workpiece.bbox`` for
    its offsets, so the step must declare itself position-sensitive
    so the IntentBuilder folds ``transform_revision`` into the
    compute token."""
    step = engrave_step_class(name="engrave")
    assert step.is_position_sensitive() is True


@pytest.mark.parametrize(
    "attr,value",
    [
        ("auto_levels", False),
        ("black_point", 80),
        ("white_point", 200),
        ("threshold", 200),
        ("dither_algorithm", "BAYER4"),
    ],
)
def test_raster_compute_token_changes_on_image_preprocess_params(
    engrave_step_class,
    test_machine_and_config,
    attr,
    value,
):
    """Changing any raster image-preprocessing setting must invalidate
    the workpiece compute cache.

    The levels (black/white points), threshold and dither
    are baked into the preprocessed image the assembler consumes, so a
    token that omits them would replay the exact same ops regardless of
    the brightness settings.
    """
    machine, context = test_machine_and_config
    step = engrave_step_class.create(context, name="engrave")
    wp = WorkPiece(name="wp")
    wp.set_size(20.0, 20.0)
    doc = _make_doc(step, wp)

    before = IntentBuilder(machine=machine).build(doc)
    wpk = workpiece_key(wp.uid, step.uid)
    before_t = next(n.version_token for n in before if n.key == wpk)

    if attr == "dither_algorithm":
        step.set_dither_algorithm(value)
    else:
        setattr(step, attr, value)
    after = IntentBuilder(machine=machine).build(doc)
    after_t = next(n.version_token for n in after if n.key == wpk)
    assert before_t != after_t


def test_compute_token_changes_on_workpiece_image_edits(
    engrave_step_class, test_machine_and_config
):
    """Image edits live on the workpiece and are baked into the image
    every raster step consumes, so changing them must invalidate the
    workpiece compute cache."""
    machine, context = test_machine_and_config
    step = engrave_step_class.create(context, name="engrave")
    wp = WorkPiece(name="wp")
    wp.set_size(20.0, 20.0)
    doc = _make_doc(step, wp)

    before = IntentBuilder(machine=machine).build(doc)
    wpk = workpiece_key(wp.uid, step.uid)
    before_t = next(n.version_token for n in before if n.key == wpk)

    wp.image_edits = [ImageEditStep("invert")]
    after = IntentBuilder(machine=machine).build(doc)
    after_t = next(n.version_token for n in after if n.key == wpk)
    assert before_t != after_t


# ----------------------------------------------------------------------
# Stock resolution
# ----------------------------------------------------------------------


def _make_doc_with_stock(
    step: _TestStep,
    wp: WorkPiece,
    stock_visible: bool = True,
    stock_enabled: bool = True,
) -> Doc:
    """Build a Doc containing *step*, *wp*, and a single visible
    StockItem backed by a rectangular StockAsset."""
    doc = _make_doc(step, wp)
    asset = StockAsset(name="sheet", geometry=None)

    # Give the asset a 100×80 mm rectangle.
    geo = Geometry()
    geo.move_to(0, 0)
    geo.line_to(100, 0)
    geo.line_to(100, 80)
    geo.line_to(0, 80)
    geo.close_path()
    asset.geometry = geo
    doc.add_asset(asset)
    item = StockItem(stock_asset_uid=asset.uid, name="sheet")
    item.visible = stock_visible
    item.enabled = stock_enabled
    # Place and size it far from the workarea rectangle so a resolved
    # geometry can be attributed to the stock or to the fallback.
    item.matrix = Matrix.translation(500, 400) @ Matrix.scale(120, 90)
    doc.add_child(item)
    return doc


def test_stock_items_resolved_into_geometries(isolated_machine):
    """Visible StockItems must produce world-rect geometries in the
    resolved stock list (not just the machine workarea fallback)."""
    step = _TestStep(name="s1")
    wp = WorkPiece(name="wp")
    doc = _make_doc_with_stock(step, wp)

    builder = IntentBuilder(machine=isolated_machine)
    builder.build(doc)
    geos = builder._resolve_stock_geometries()

    assert geos is not None
    assert len(geos) == 1
    assert not geos[0].is_empty()


def test_hidden_stock_still_bounds_the_crop(isolated_machine):
    """Hiding a stock item does not remove it from the crop boundary.

    Visibility is a display concern. A cropping step must keep clipping
    to the same stock whether it is drawn or not.
    """
    step = _TestStep(name="s1")
    wp = WorkPiece(name="wp")
    doc = _make_doc_with_stock(step, wp, stock_visible=False)
    builder = IntentBuilder(machine=isolated_machine)
    builder.build(doc)
    geos = builder._resolve_stock_geometries()
    assert geos is not None
    assert len(geos) == 1
    # The stock sits at (500, 400) at 120x90 mm; the workarea
    # fallback does not, so this identifies which one was resolved.
    assert geos[0].rect() == (500.0, 400.0, 620.0, 490.0)


def test_disabled_stock_skipped(isolated_machine):
    """A disabled stock item contributes no crop boundary.

    With no other stock, only the machine workarea fallback remains,
    which is a different rectangle from the stock's own.
    """
    step = _TestStep(name="s1")
    wp = WorkPiece(name="wp")
    doc = _make_doc_with_stock(step, wp, stock_enabled=False)

    builder = IntentBuilder(machine=isolated_machine)
    builder.build(doc)
    geos = builder._resolve_stock_geometries()

    assert geos is not None
    assert len(geos) == 1
    assert geos[0].rect() != (500.0, 400.0, 620.0, 490.0)


def test_no_stock_falls_back_to_workarea(lite_context):
    """When no StockItems exist, the machine workarea rectangle must be
    used as the stock geometry fallback."""
    machine = Machine(lite_context)
    machine.set_axis_extents(300, 200)

    step = _TestStep(name="s1")
    wp = WorkPiece(name="wp")
    doc = _make_doc(step, wp)

    builder = IntentBuilder(machine=machine)
    builder.build(doc)
    geos = builder._resolve_stock_geometries()

    assert geos is not None
    assert len(geos) == 1
    assert not geos[0].is_empty()


def test_stock_move_invalidates_compute_token(isolated_machine):
    """Moving a StockItem must change the compute token for a
    position-sensitive step (e.g. one with CropTransformer)."""
    step = _TestStep(name="s1", position_sensitive=True)
    wp = WorkPiece(name="wp")
    doc = _make_doc_with_stock(step, wp)

    before = IntentBuilder(machine=isolated_machine).build(doc)

    # Move the stock item by translating its matrix.
    stock_item = doc.stock_items[0]
    stock_item.matrix = stock_item.matrix @ Matrix.translation(50, 50)

    after = IntentBuilder(machine=isolated_machine).build(doc)

    wpk = workpiece_key(wp.uid, step.uid)
    before_t = next(n.version_token for n in before if n.key == wpk)
    after_t = next(n.version_token for n in after if n.key == wpk)
    assert before_t != after_t
