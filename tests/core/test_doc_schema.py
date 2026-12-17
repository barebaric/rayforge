"""Tests for the versioned document schema migration chain."""

import copy
import json
from pathlib import Path

import pytest
from raygeo.geo import Matrix

from rayforge.core.doc import Doc
from rayforge.core.doc_schema import (
    CURRENT_DOC_SCHEMA_VERSION,
    migrate,
)
from rayforge.core.source_asset_segment import SourceAssetSegment
from rayforge.core.vectorization_spec import PassthroughSpec

V0_DOC_PATH = Path(__file__).parent.parent / "assets" / "doc_schema_v0.ryp"

IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def _v0_doc() -> dict:
    """The v0 sample document, as saved by an older app version."""
    return json.loads(V0_DOC_PATH.read_text())


def _children(data: dict, type_name: str) -> list[dict]:
    return [child for child in data["children"] if child["type"] == type_name]


def _one(data: dict, type_name: str) -> dict:
    items = _children(data, type_name)
    assert len(items) == 1
    return items[0]


def test_migrate_v0_to_flat_shape():
    migrated = migrate(copy.deepcopy(_v0_doc()))

    assert migrated["schema_version"] == CURRENT_DOC_SCHEMA_VERSION
    assert "active_layer_index" not in migrated

    types = [child["type"] for child in migrated["children"]]
    assert types == [
        "setup",
        "setup",
        "stockitem",
        "workflow",
        "workpiece",
        "workflow",
    ]

    cut_setup, engrave_setup = _children(migrated, "setup")
    assert migrated["active_setup_uid"] == engrave_setup["uid"]
    assert cut_setup["name"] == "Layer 1"
    assert cut_setup["wcs"] == "G55"
    assert cut_setup["stock_uids"] == ["stock-1"]
    assert engrave_setup["name"] == "Layer 2"
    assert engrave_setup["stock_uids"] == []

    cut_workflow, engrave_workflow = _children(migrated, "workflow")
    assert cut_workflow["uid"] == "layer-1"
    assert cut_workflow["name"] == "Cut"
    assert cut_workflow["color"] == "#ff0000"
    assert cut_workflow["post_processors_dicts"] == [
        {"name": "MeshCorrection"}
    ]
    assert cut_workflow["setup_uid"] == cut_setup["uid"]
    assert "target_uids" not in cut_workflow
    assert engrave_workflow["uid"] == "layer-2"
    assert engrave_workflow["name"] == "Engrave"
    assert engrave_workflow["setup_uid"] == engrave_setup["uid"]

    part = _one(migrated, "workpiece")
    assert part["uid"] == "wp-1"
    assert part["matrix"] == IDENTITY

    stock = _one(migrated, "stockitem")
    assert stock["uid"] == "stock-1"


def test_migrate_groups_layers_by_setup():
    v0 = _v0_doc()
    v0["children"][1]["wcs"] = v0["children"][0]["wcs"]
    v0["children"][1]["visible"] = True

    migrated = migrate(v0)

    setups = _children(migrated, "setup")
    assert len(setups) == 1
    workflows = _children(migrated, "workflow")
    assert [workflow["name"] for workflow in workflows] == [
        "Cut",
        "Engrave",
    ]
    assert [workflow["setup_uid"] for workflow in workflows] == [
        setups[0]["uid"],
        setups[0]["uid"],
    ]


def test_migrate_bakes_layer_transform_into_children():
    """The old layer transform lands on the content, not the workflow.

    A workflow's matrix is not consumed by anything, so the migration
    does not carry it; only the items that are actually placed get the
    baked transform.
    """
    v0 = _v0_doc()
    transform = Matrix.translation(10, 20)
    v0["children"][0]["matrix"] = transform.to_list()

    migrated = migrate(v0)

    workflow = _children(migrated, "workflow")[0]
    assert "matrix" not in workflow
    assert _one(migrated, "workpiece")["matrix"] == transform.to_list()


def test_migrate_renames_embedded_import_mode():
    migrated = migrate(copy.deepcopy(_v0_doc()))
    workpiece = _one(migrated, "workpiece")
    spec = workpiece["source_segment"]["import_spec"]
    assert spec["layer_import_mode"] == "new_workflows"


def _v6_segment_doc() -> dict:
    """A schema-6 document whose segment stores the flat spec."""
    return {
        "schema_version": 6,
        "uid": "doc-1",
        "type": "doc",
        "children": [
            {
                "uid": "wp-1",
                "type": "workpiece",
                "name": "Part",
                "matrix": copy.deepcopy(IDENTITY),
                "source_segment": {
                    "source_asset_uid": "asset-1",
                    "vectorization_spec": {
                        "type": "PassthroughSpec",
                        "active_layer_ids": ["layer-1"],
                        "layer_import_mode": "map_to_existing",
                        "target_workflow_uid": "wf-1",
                        "layer_source": "layers",
                        "color_attr": "any",
                        "trim_padding": 0.01,
                        "flatten_z": True,
                        "repair_outlines": False,
                        "repair_tolerance_mm": None,
                        "ppi": 96.0,
                    },
                },
            }
        ],
    }


def test_migrate_splits_a_segment_into_an_import_spec():
    """The document choices leave the vectorization spec."""
    migrated = migrate(copy.deepcopy(_v6_segment_doc()))

    segment = _one(migrated, "workpiece")["source_segment"]
    assert segment["source_asset_uid"] == "asset-1"
    assert "vectorization_spec" not in segment
    import_spec = segment["import_spec"]
    assert import_spec["active_layer_ids"] == ["layer-1"]
    assert import_spec["layer_import_mode"] == "map_to_existing"
    assert import_spec["target_workflow_uid"] == "wf-1"

    vectorization = import_spec["vectorization"]
    assert vectorization["type"] == "PassthroughSpec"
    assert vectorization["layer_source"] == "layers"
    for key in (
        "active_layer_ids",
        "layer_import_mode",
        "target_workflow_uid",
    ):
        assert key not in vectorization

    parsed = SourceAssetSegment.from_dict(segment)
    assert parsed.import_spec.active_layer_ids == ["layer-1"]
    assert parsed.import_spec.layer_import_mode.value == "map_to_existing"
    assert isinstance(parsed.import_spec.vectorization, PassthroughSpec)


def test_migrate_moves_document_stock_to_first_setup():
    migrated = migrate(copy.deepcopy(_v0_doc()))
    first = _children(migrated, "setup")[0]
    assert first["stock_uids"] == ["stock-1"]
    assert _one(migrated, "stockitem")["uid"] == "stock-1"


def test_migrate_is_idempotent():
    once = migrate(copy.deepcopy(_v0_doc()))
    twice = migrate(copy.deepcopy(once))
    assert twice == once


def test_current_schema_keeps_explicit_part_lists():
    data = {
        "uid": "doc",
        "type": "doc",
        "schema_version": CURRENT_DOC_SCHEMA_VERSION,
        "assets": [],
        "children": [
            {
                "uid": "setup-1",
                "type": "setup",
                "name": "Setup 1",
                "stock_uids": [],
            },
            {
                "uid": "wp-a",
                "type": "workpiece",
                "name": "A",
                "matrix": IDENTITY,
                "children": [],
            },
            {
                "uid": "wf-1",
                "type": "workflow",
                "workflow_type": "WorkflowByStep",
                "name": "Workflow",
                "matrix": IDENTITY,
                "setup_uid": "setup-1",
                "children": [
                    {
                        "uid": "step-1",
                        "type": "step",
                        "typelabel": "Contour",
                        "matrix": IDENTITY,
                        "target_uids": ["wp-a"],
                        "children": [],
                    }
                ],
            },
        ],
    }

    assert migrate(copy.deepcopy(data)) == data


def test_migrate_keeps_unknown_keys():
    v0 = _v0_doc()
    v0["future_doc_field"] = {"x": 1}
    v0["children"][0]["future_layer_field"] = "kept"
    migrated = migrate(copy.deepcopy(v0))
    assert migrated["future_doc_field"] == {"x": 1}
    assert _children(migrated, "workflow")[0]["future_layer_field"] == "kept"


def test_migrate_does_not_mutate_input():
    v0 = _v0_doc()
    snapshot = copy.deepcopy(v0)
    migrate(v0)
    assert v0 == snapshot


def test_migrate_current_document_is_unchanged():
    data = {
        "uid": "doc-uid",
        "type": "doc",
        "schema_version": CURRENT_DOC_SCHEMA_VERSION,
        "children": [
            {
                "uid": "setup-1",
                "type": "setup",
                "name": "Setup 1",
                "stock_uids": [],
            }
        ],
    }
    assert migrate(copy.deepcopy(data)) == data


def test_doc_round_trip_stamps_version():
    doc = Doc()
    data = doc.to_dict()
    assert data["schema_version"] == CURRENT_DOC_SCHEMA_VERSION

    restored = Doc.from_dict(data)
    assert len(restored.setups) == 1
    assert restored.setups[0].uid == doc.setups[0].uid
    assert restored.active_setup is restored.setups[0]
    assert restored.workflows[0].uid == doc.workflows[0].uid


def test_saving_a_v0_document_writes_the_flat_schema():
    doc = Doc.from_dict(_v0_doc())
    data = doc.to_dict()
    assert data["schema_version"] == CURRENT_DOC_SCHEMA_VERSION
    assert [child["type"] for child in data["children"]][:2] == [
        "setup",
        "setup",
    ]
    assert doc.active_setup is not None
    assert data["active_setup_uid"] == doc.active_setup.uid
    assert [workflow.name for workflow in doc.workflows] == [
        "Cut",
        "Engrave",
    ]
    assert [setup.name for setup in doc.setups] == ["Layer 1", "Layer 2"]


def test_unknown_future_version_is_loaded_as_is(caplog):
    data = {
        "uid": "doc-uid",
        "type": "doc",
        "schema_version": CURRENT_DOC_SCHEMA_VERSION + 5,
        "assets": [],
        "children": [],
    }
    with caplog.at_level("WARNING"):
        result = migrate(copy.deepcopy(data))
    assert result == data
    assert any("newer" in record.message for record in caplog.records)


@pytest.mark.parametrize("version", [0, None])
def test_missing_or_zero_version_runs_chain(version):
    data = _v0_doc()
    if version is None:
        data.pop("active_layer_index", None)
    else:
        data["schema_version"] = version
    result = migrate(copy.deepcopy(data))
    assert result["schema_version"] == CURRENT_DOC_SCHEMA_VERSION
    assert result["children"][0]["type"] == "setup"


def test_newer_schema_sets_flag():
    newer = CURRENT_DOC_SCHEMA_VERSION + 3
    data = {
        "uid": "doc-uid",
        "type": "doc",
        "schema_version": newer,
        "children": [],
    }
    doc = Doc.from_dict(data)
    assert doc.newer_schema_version == newer


def test_current_schema_has_no_newer_flag():
    assert Doc().newer_schema_version is None
    assert Doc.from_dict(Doc().to_dict()).newer_schema_version is None


def test_migrate_uses_workflow_name_when_layer_matches_part():
    """A layer named after its only part keeps the workflow's name."""
    v0 = _v0_doc()
    v0["children"] = [v0["children"][0]]
    v0["children"][0]["children"][1]["name"] = "Cut"
    v0["children"][0]["name"] = "Cut"
    v0["children"][0]["children"][0]["name"] = "Cut Workflow"
    v0["children"][0]["visible"] = True

    migrated = migrate(v0)

    assert _one(migrated, "workflow")["name"] == "Cut Workflow"


def test_migrate_hidden_stock_becomes_disabled():
    """A hidden stock item from before the split loads as disabled.

    Hiding a stock item used to remove it from the job, so an old file
    whose stock was hidden must keep producing the same output now that
    visibility is display-only.
    """
    data = Doc().to_dict()
    data["schema_version"] = 2
    data["children"].append(
        {
            "uid": "stock-1",
            "type": "stockitem",
            "name": "Hidden Stock",
            "matrix": IDENTITY,
            "stock_asset_uid": "asset-1",
            "visible": False,
        }
    )

    migrated = migrate(data)

    item = _one(migrated, "stockitem")
    assert item["visible"] is False
    assert item["enabled"] is False


def test_migrate_visible_stock_stays_enabled():
    data = Doc().to_dict()
    data["schema_version"] = 2
    data["children"].append(
        {
            "uid": "stock-1",
            "type": "stockitem",
            "name": "Shown Stock",
            "matrix": IDENTITY,
            "stock_asset_uid": "asset-1",
            "visible": True,
        }
    )

    migrated = migrate(data)

    assert _one(migrated, "stockitem")["enabled"] is True


def test_migrate_keeps_an_existing_enabled_flag():
    """The migration does not overwrite a flag the file already has."""
    data = Doc().to_dict()
    data["schema_version"] = 2
    data["children"].append(
        {
            "uid": "stock-1",
            "type": "stockitem",
            "name": "Stock",
            "matrix": IDENTITY,
            "stock_asset_uid": "asset-1",
            "visible": True,
            "enabled": False,
        }
    )

    migrated = migrate(data)

    assert _one(migrated, "stockitem")["enabled"] is False


def test_migrate_v3_renames_step_targets():
    """A step's old workpiece_uids key becomes a target object list."""
    data = Doc().to_dict()
    data["schema_version"] = 3
    data["children"].append(
        {"uid": "wf-1", "type": "workflow", "name": "W", "children": []}
    )
    workflow = data["children"][-1]
    workflow["children"].append(
        {
            "uid": "step-1",
            "type": "step",
            "step_type": "ContourStep",
            "name": "Cut",
            "visible": True,
            "workpiece_uids": ["wp-a", "wp-b"],
            "generated_workpiece_uid": None,
        }
    )

    migrated = migrate(data)

    migrated_workflow = next(
        child for child in migrated["children"] if child["uid"] == "wf-1"
    )
    step = migrated_workflow["children"][-1]
    assert migrated["schema_version"] == CURRENT_DOC_SCHEMA_VERSION
    assert step["targets"] == [{"uid": "wp-a"}, {"uid": "wp-b"}]
    assert "target_uids" not in step
    assert "workpiece_uids" not in step
    assert "generated_workpiece_uid" not in step


def test_migrate_v3_folds_the_single_workpiece_key():
    """A step with only the single-target key keeps that one target."""
    data = Doc().to_dict()
    data["schema_version"] = 3
    data["children"].append(
        {"uid": "wf-1", "type": "workflow", "name": "W", "children": []}
    )
    workflow = data["children"][-1]
    workflow["children"].append(
        {
            "uid": "step-1",
            "type": "step",
            "step_type": "ContourStep",
            "name": "Cut",
            "visible": True,
            "generated_workpiece_uid": "wp-only",
        }
    )

    migrated = migrate(data)

    migrated_workflow = next(
        child for child in migrated["children"] if child["uid"] == "wf-1"
    )
    step = migrated_workflow["children"][-1]
    assert step["targets"] == [{"uid": "wp-only"}]
    assert "target_uids" not in step
    assert "generated_workpiece_uid" not in step


def test_migrate_v7_turns_target_uids_into_target_objects():
    """A v7 step's bare target uids become explicit target objects."""
    data = Doc().to_dict()
    data["schema_version"] = 7
    data["children"].append(
        {"uid": "wf-1", "type": "workflow", "name": "W", "children": []}
    )
    workflow = data["children"][-1]
    workflow["children"].append(
        {
            "uid": "step-1",
            "type": "step",
            "step_type": "ContourStep",
            "name": "Cut",
            "visible": True,
            "target_uids": ["wp-a"],
        }
    )

    migrated = migrate(data)

    migrated_workflow = next(
        child for child in migrated["children"] if child["uid"] == "wf-1"
    )
    step = migrated_workflow["children"][-1]
    assert migrated["schema_version"] == CURRENT_DOC_SCHEMA_VERSION
    assert step["targets"] == [{"uid": "wp-a"}]
    assert "target_uids" not in step


def test_migrate_v5_gives_every_workflow_its_type():
    data = {
        "uid": "doc",
        "type": "doc",
        "schema_version": 5,
        "children": [
            {
                "uid": "wf-1",
                "type": "workflow",
                "name": "Workflow 1",
                "children": [],
            }
        ],
    }

    migrated = migrate(copy.deepcopy(data))

    assert migrated["children"][0]["workflow_type"] == "WorkflowByStep"


def test_migrate_v5_keeps_an_unknown_workflow_type():
    data = {
        "uid": "doc",
        "type": "doc",
        "schema_version": 5,
        "children": [
            {
                "uid": "wf-1",
                "type": "workflow",
                "workflow_type": "SomeFutureWorkflow",
                "name": "Workflow 1",
                "children": [],
            }
        ],
    }

    migrated = migrate(copy.deepcopy(data))

    assert migrated["children"][0]["workflow_type"] == "SomeFutureWorkflow"


def test_migrate_v3_leaves_a_stepless_step_alone():
    """A step that named no target gains no target list."""
    data = Doc().to_dict()
    data["schema_version"] = 3
    data["children"].append(
        {"uid": "wf-1", "type": "workflow", "name": "W", "children": []}
    )
    workflow = data["children"][-1]
    workflow["children"].append(
        {
            "uid": "step-1",
            "type": "step",
            "step_type": "CommandStep",
            "name": "Command",
            "visible": True,
        }
    )

    migrated = migrate(data)

    migrated_workflow = next(
        child for child in migrated["children"] if child["uid"] == "wf-1"
    )
    step = migrated_workflow["children"][-1]
    assert "target_uids" not in step
    assert "workpiece_uids" not in step
