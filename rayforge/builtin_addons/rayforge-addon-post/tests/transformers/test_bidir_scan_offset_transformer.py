from typing import TYPE_CHECKING, cast

import pytest
from post_processors.transformers import BidirScanOffsetTransformer
from raygeo.ops import Ops
from raygeo.ops.types import CommandType

if TYPE_CHECKING:
    from rayforge.machine.models.machine import Machine


def _apply(transformer, ops, settings=None, machine=None):
    """Run a transformer through the Rust spec dispatch."""
    if not transformer.enabled:
        return
    specs = [transformer.to_spec(None, None, machine, settings=settings)]
    Ops.apply_transformers(ops, specs, progress_cb=None)


@pytest.fixture
def transformer() -> BidirScanOffsetTransformer:
    """Provides a default, enabled BidirScanOffsetTransformer instance."""
    return BidirScanOffsetTransformer(enabled=True)


def _build_zigzag() -> Ops:
    """Three-row zigzag raster: row0 LTR, row1 RTL, row2 LTR."""
    ops = Ops()
    ops.move_to(0.0, 0.6, 0.0)
    ops.scan_to(2.0, 0.6, 0.0, power_values=[200, 200, 200, 200])
    ops.move_to(2.0, 0.5, 0.0)
    ops.scan_to(0.0, 0.5, 0.0, power_values=[210, 210, 210, 210])
    ops.move_to(0.0, 0.4, 0.0)
    ops.scan_to(2.0, 0.4, 0.0, power_values=[220, 220, 220, 220])
    return ops


def test_serialization_and_deserialization():
    original = BidirScanOffsetTransformer(enabled=False)
    data = original.to_dict()
    recreated = BidirScanOffsetTransformer.from_dict(data)
    assert data["name"] == "BidirScanOffsetTransformer"
    assert data["enabled"] is False
    assert isinstance(recreated, BidirScanOffsetTransformer)
    assert recreated.enabled is False


def test_no_op_when_disabled():
    ops = _build_zigzag()
    original = [ops.endpoint(i) for i in range(ops.len())]

    transformer = BidirScanOffsetTransformer(enabled=False)
    transformer.offset_mm = 0.3
    _apply(transformer, ops)

    assert [ops.endpoint(i) for i in range(ops.len())] == original


def test_no_op_with_zero_offset(transformer: BidirScanOffsetTransformer):
    ops = _build_zigzag()
    original = [ops.endpoint(i) for i in range(ops.len())]

    _apply(transformer, ops)

    assert [ops.endpoint(i) for i in range(ops.len())] == original


def test_no_op_without_settings(transformer: BidirScanOffsetTransformer):
    ops = _build_zigzag()
    original = [ops.endpoint(i) for i in range(ops.len())]

    _apply(transformer, ops)

    assert [ops.endpoint(i) for i in range(ops.len())] == original


def test_shifts_only_right_to_left_passes(
    transformer: BidirScanOffsetTransformer,
):
    ops = _build_zigzag()

    transformer.offset_mm = 0.3
    _apply(transformer, ops)

    assert ops.len() == 6
    # Row 0 (LTR): untouched.
    assert ops.command_type(0) == CommandType.MOVE_TO
    assert ops.endpoint(0) == pytest.approx((0.0, 0.6, 0.0))
    assert ops.command_type(1) == CommandType.SCAN_LINE
    assert ops.endpoint(1) == pytest.approx((2.0, 0.6, 0.0))
    assert list(ops.scanline_data(1)) == [200, 200, 200, 200]
    # Row 1 (RTL): entry MoveTo and ScanLine endpoint both shifted by +0.3.
    assert ops.command_type(2) == CommandType.MOVE_TO
    assert ops.endpoint(2) == pytest.approx((2.3, 0.5, 0.0))
    assert ops.command_type(3) == CommandType.SCAN_LINE
    assert ops.endpoint(3) == pytest.approx((0.3, 0.5, 0.0))
    assert list(ops.scanline_data(3)) == [210, 210, 210, 210]
    # Row 2 (LTR): untouched, including the absolute MoveTo into it.
    assert ops.command_type(4) == CommandType.MOVE_TO
    assert ops.endpoint(4) == pytest.approx((0.0, 0.4, 0.0))
    assert ops.command_type(5) == CommandType.SCAN_LINE
    assert ops.endpoint(5) == pytest.approx((2.0, 0.4, 0.0))
    assert list(ops.scanline_data(5)) == [220, 220, 220, 220]


def test_negative_offset_shifts_left(transformer: BidirScanOffsetTransformer):
    ops = _build_zigzag()

    transformer.offset_mm = -0.5
    _apply(transformer, ops)

    assert ops.endpoint(2) == pytest.approx((1.5, 0.5, 0.0))
    assert ops.endpoint(3) == pytest.approx((-0.5, 0.5, 0.0))


def test_preserves_intermediate_state_commands(
    transformer: BidirScanOffsetTransformer,
):
    """A SetPower between the entry MoveTo and the ScanLine must survive."""
    ops = Ops()
    ops.move_to(2.0, 0.5, 0.0)
    ops.set_power(0.5)
    ops.scan_to(0.0, 0.5, 0.0, power_values=[210, 210, 210, 210])

    transformer.offset_mm = 0.3
    _apply(transformer, ops)

    assert ops.len() == 3
    assert ops.command_type(0) == CommandType.MOVE_TO
    assert ops.endpoint(0) == pytest.approx((2.3, 0.5, 0.0))
    assert ops.command_type(1) == CommandType.SET_POWER
    assert ops.power(1) == pytest.approx(0.5)
    assert ops.command_type(2) == CommandType.SCAN_LINE
    assert ops.endpoint(2) == pytest.approx((0.3, 0.5, 0.0))


TABLE = [[1000.0, 0.1], [3000.0, 0.3]]


class _MachineWithTable:
    """Stand-in exposing just the machine attribute the transformer reads.

    ``Machine`` needs a ``RayforgeContext`` to construct, which these
    unit tests have no reason to build; the transformer only touches
    ``bidir_offset_table``.
    """

    def __init__(self, table):
        self.bidir_offset_table = sorted(
            (float(s), float(o)) for s, o in table
        )


def _machine_with_table(table) -> "Machine":
    """A machine carrying the bidirectional scan offset *table*."""
    return cast("Machine", _MachineWithTable(table))


@pytest.mark.parametrize(
    "settings, table, expected",
    [
        ({"bidir_x_offset_mm": 0.25}, TABLE, 0.25),
        ({"bidir_x_offset_mm": 0.25, "cut_speed": 2000}, TABLE, 0.25),
        ({"bidir_x_offset_mm": 0.0, "cut_speed": 2000}, TABLE, 0.2),
        ({"cut_speed": 500}, TABLE, 0.1),
        ({}, TABLE, 0.0),
        ({"cut_speed": 2000}, [], 0.0),
    ],
)
def test_step_offset_overrides_machine_table(
    transformer: BidirScanOffsetTransformer, settings, table, expected
):
    machine = _machine_with_table(table)
    spec = transformer.to_spec(None, None, machine, settings=settings)
    assert spec.offset_mm == pytest.approx(expected)


def test_machine_table_shifts_right_to_left_passes(
    transformer: BidirScanOffsetTransformer,
):
    ops = _build_zigzag()

    _apply(
        transformer,
        ops,
        settings={"cut_speed": 3000},
        machine=_machine_with_table(TABLE),
    )

    assert ops.endpoint(2) == pytest.approx((2.3, 0.5, 0.0))
    assert ops.endpoint(3) == pytest.approx((0.3, 0.5, 0.0))
