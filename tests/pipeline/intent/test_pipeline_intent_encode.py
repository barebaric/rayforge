"""
Tests for :mod:`rayforge.pipeline.intent_builder`.

These tests build a small :class:`~rayforge.core.doc.Doc` with a
single step (and two workpieces) and verify the keys, version tokens,
and the position-sensitive folding rule.
"""

import pytest
from raygeo.cnc.execution.specs import (
    EncodeSpec,
)
from raygeo.geo import Geometry
from raygeo.ops.convert import GcodeSpec, PythonEncoder
from raygeo.pipeline.execute import execute_stages

import rayforge.machine.driver as driver_module
from rayforge.core.workpiece import WorkPiece
from rayforge.machine.driver.dummy import NoDeviceDriver
from rayforge.pipeline.artifact.encoded import (
    EncodedOutput,
    MachineCodeOpMap,
)
from rayforge.pipeline.intent.keys import (
    job_encode_key,
    job_machinexform_key,
)
from rayforge.pipeline.intent.validation import (
    UnavailableDriverError,
)
from rayforge.pipeline.intent_builder import IntentBuilder
from tests.pipeline.intent.helpers import _make_doc, _TestStep


def test_job_encode_node_emits_encode_spec(
    contour_step_class, test_machine_and_config
):
    """The IntentBuilder appends a job encode node carrying an
    EncodeSpec (Compute stage wrapping an encoder) after the job
    aggregate."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    wp = WorkPiece(name="wp")
    doc = _make_doc(step, wp)

    nodes = IntentBuilder(machine=machine).build(doc)
    ek = job_encode_key()
    encode_nodes = [n for n in nodes if n.key == ek]
    assert len(encode_nodes) == 1
    assert isinstance(encode_nodes[0].stage, EncodeSpec)
    assert encode_nodes[0].stage.source_key == job_machinexform_key()


class _NativeGcodeDriver(NoDeviceDriver):
    """A dummy G-code driver for encoder routing tests."""


class _NonGcodeDriver(NoDeviceDriver):
    """A dummy non-G-code driver for encoder routing tests."""

    uses_gcode = False

    @classmethod
    def create_encoder(cls, machine):
        class _Encoder:
            def encode(self, ops, machine, doc):
                return EncodedOutput(text="", op_map=MachineCodeOpMap())

        return _Encoder()


driver_module.register_driver(_NativeGcodeDriver)
driver_module.register_driver(_NonGcodeDriver)


def test_encode_routes_grbl_driver_to_native_gcode_spec(isolated_machine):
    """A G-code driver on the Grbl dialect encodes via the native
    Rust GcodeSpec."""
    isolated_machine.driver_name = _NativeGcodeDriver.__name__
    doc = _make_doc(_TestStep(name="s1"), WorkPiece(name="wp"))

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    ek = job_encode_key()
    spec = next(n.stage for n in nodes if n.key == ek)
    assert isinstance(spec.encoder.spec, GcodeSpec)


def test_encode_routes_non_gcode_driver_to_driver_encoder(isolated_machine):
    """A non-G-code driver encodes via its own encoder even when the
    machine carries a leftover Grbl dialect (issue #420)."""
    isolated_machine.driver_name = _NonGcodeDriver.__name__
    assert isolated_machine.dialect is not None
    doc = _make_doc(_TestStep(name="s1"), WorkPiece(name="wp"))

    nodes = IntentBuilder(machine=isolated_machine).build(doc)
    ek = job_encode_key()
    spec = next(n.stage for n in nodes if n.key == ek)
    assert isinstance(spec.encoder.spec, PythonEncoder)


def test_encode_rejects_unavailable_driver(isolated_machine):
    """A machine that names a driver this build does not provide must
    fail instead of silently encoding G-code with the dummy driver."""
    isolated_machine.driver_name = "RemovedAddonDriver"
    doc = _make_doc(_TestStep(name="s1"), WorkPiece(name="wp"))

    with pytest.raises(UnavailableDriverError) as excinfo:
        IntentBuilder(machine=isolated_machine).build(doc)

    assert "RemovedAddonDriver" in str(excinfo.value)


def test_encode_accepts_dummy_driver(isolated_machine):
    """The dummy driver is a legitimate configuration (no machine)."""
    isolated_machine.driver_name = NoDeviceDriver.__name__
    doc = _make_doc(_TestStep(name="s1"), WorkPiece(name="wp"))

    nodes = IntentBuilder(machine=isolated_machine).build(doc)

    assert any(n.key == job_encode_key() for n in nodes)


def test_job_encode_token_changes_on_machine_swap(
    contour_step_class, test_machine_and_config
):
    """A machine-level change (gcode_precision) invalidates the encode
    token."""
    machine, context = test_machine_and_config
    step = contour_step_class.create(context, name="cut")
    wp = WorkPiece(name="wp")
    doc = _make_doc(step, wp)

    before = IntentBuilder(machine=machine).build(doc)
    ek = job_encode_key()
    before_t = next(n.version_token for n in before if n.key == ek)

    machine.gcode_precision = 5
    after = IntentBuilder(machine=machine).build(doc)
    after_t = next(n.version_token for n in after if n.key == ek)
    assert before_t != after_t


def test_machine_token_ignores_unused_wcs_offset(isolated_machine):
    step = _TestStep(name="s1")
    doc = _make_doc(step, WorkPiece(name="wp"))
    before = IntentBuilder(machine=isolated_machine).build(doc)

    isolated_machine.update_wcs_offset("G55", (10.0, 20.0, 0.0))
    after = IntentBuilder(machine=isolated_machine).build(doc)

    before_t = next(
        n.version_token for n in before if n.key == job_machinexform_key()
    )
    after_t = next(
        n.version_token for n in after if n.key == job_machinexform_key()
    )
    assert after_t == before_t


def test_machine_token_tracks_active_wcs_offset(isolated_machine):
    step = _TestStep(name="s1")
    doc = _make_doc(step, WorkPiece(name="wp"))
    before = IntentBuilder(machine=isolated_machine).build(doc)

    slot = isolated_machine.active_wcs
    x, y, z = isolated_machine.get_wcs_offset(slot)
    isolated_machine.update_wcs_offset(slot, (x, y, z + 5.0))
    after = IntentBuilder(machine=isolated_machine).build(doc)

    before_t = next(
        n.version_token for n in before if n.key == job_machinexform_key()
    )
    after_t = next(
        n.version_token for n in after if n.key == job_machinexform_key()
    )
    assert after_t != before_t


def test_machine_token_tracks_effective_layer_wcs_offset(isolated_machine):
    step = _TestStep(name="s1")
    doc = _make_doc(step, WorkPiece(name="wp"))
    doc.setups[0].set_wcs("G55")
    before = IntentBuilder(machine=isolated_machine).build(doc)

    isolated_machine.update_wcs_offset("G55", (10.0, 20.0, 0.0))
    after = IntentBuilder(machine=isolated_machine).build(doc)

    before_t = next(
        n.version_token for n in before if n.key == job_machinexform_key()
    )
    after_t = next(
        n.version_token for n in after if n.key == job_machinexform_key()
    )
    assert after_t != before_t


def test_machine_token_tracks_driver_args(isolated_machine):
    """Encoder setup lives in the driver args, so changing one must
    invalidate the cached encode (e.g. a raster resolution)."""
    step = _TestStep(name="s1")
    doc = _make_doc(step, WorkPiece(name="wp"))
    before = IntentBuilder(machine=isolated_machine).build(doc)

    isolated_machine.driver_args = {
        **isolated_machine.driver_args,
        "resolution": "500",
    }
    after = IntentBuilder(machine=isolated_machine).build(doc)

    before_t = next(
        n.version_token for n in before if n.key == job_encode_key()
    )
    after_t = next(n.version_token for n in after if n.key == job_encode_key())
    assert after_t != before_t


def test_contour_job_encodes_through_raygeo(
    contour_step_class, test_machine_and_config
):
    """A contour-only document runs end-to-end through execute_stages:
    workpiece compute → step aggregate → job aggregate → encode,
    producing G-code machine output."""
    machine, context = test_machine_and_config
    machine.hydrate()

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
    ek = job_encode_key()

    completed = []

    def on_completed(node):
        completed.append(node)

    execute_stages(nodes, on_completed)

    enc_result = next(c for c in completed if c.key == ek)
    assert enc_result.error is None, enc_result.error
    assert enc_result.output is not None
    # The MachineCode variant carries non-empty G-code text.
    assert enc_result.output.text is not None
    assert len(enc_result.output.text) > 0
