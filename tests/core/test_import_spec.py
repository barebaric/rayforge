"""Tests for the import specification and its serialization."""

from rayforge.core.import_spec import ImportSpec, LayerImportMode, RunOrder
from rayforge.core.vectorization_spec import LayerSource, PassthroughSpec


def test_round_trip_keeps_the_document_choices():
    spec = ImportSpec(
        PassthroughSpec(layer_source=LayerSource.COLORS),
        active_layer_ids=["#ff0000"],
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
        target_workflow_uid="wf-1",
    )

    parsed = ImportSpec.from_dict(spec.to_dict())

    assert parsed == spec


def test_to_dict_leaves_out_the_fields_the_parts_do_not_need():
    spec = ImportSpec(
        PassthroughSpec(),
        run_order=RunOrder.PART_BY_PART,
        step_type_of_color=lambda color: "EngraveStep",
    )

    data = spec.to_dict()

    assert "run_order" not in data
    assert "step_type_of_color" not in data
    assert data["vectorization"]["type"] == "PassthroughSpec"


def test_from_dict_reads_a_run_order_an_earlier_build_stored():
    data = ImportSpec(PassthroughSpec()).to_dict()
    data["run_order"] = RunOrder.LAYER_BY_LAYER.value

    parsed = ImportSpec.from_dict(data)

    assert parsed.run_order is RunOrder.LAYER_BY_LAYER
