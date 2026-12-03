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
    assert "workpiece_uids" not in cut_workflow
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
    v0 = _v0_doc()
    transform = Matrix.translation(10, 20)
    v0["children"][0]["matrix"] = transform.to_list()

    migrated = migrate(v0)

    workflow = _children(migrated, "workflow")[0]
    assert workflow["matrix"] == transform.to_list()
    assert _one(migrated, "workpiece")["matrix"] == transform.to_list()


def test_migrate_renames_embedded_import_mode():
    migrated = migrate(copy.deepcopy(_v0_doc()))
    workpiece = _one(migrated, "workpiece")
    spec = workpiece["source_segment"]["vectorization_spec"]
    assert spec["layer_import_mode"] == "new_workflows"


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
                "name": "Workflow",
                "matrix": IDENTITY,
                "setup_uid": "setup-1",
                "children": [
                    {
                        "uid": "step-1",
                        "type": "step",
                        "typelabel": "Contour",
                        "matrix": IDENTITY,
                        "visible": True,
                        "workpiece_uids": ["wp-a"],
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


def _v1_doc() -> dict:
    return {
        "uid": "doc",
        "type": "doc",
        "schema_version": 1,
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
                "name": "Workflow",
                "matrix": IDENTITY,
                "setup_uid": "setup-1",
                "children": [
                    {
                        "uid": "step-1",
                        "type": "step",
                        "typelabel": "Contour",
                        "matrix": IDENTITY,
                        "visible": True,
                        "workpiece_uids": ["wp-a"],
                        "children": [],
                    }
                ],
            },
        ],
    }


def test_migrate_v1_adds_workflow_type():
    migrated = migrate(copy.deepcopy(_v1_doc()))
    assert _one(migrated, "workflow")["workflow_type"] == "StepwiseWorkflow"


def test_migrate_v1_moves_step_targets_to_part_target_uids():
    migrated = migrate(copy.deepcopy(_v1_doc()))

    step = migrated["children"][-1]["children"][0]
    assert step["part_target_uids"] == ["wp-a"]


def test_migrate_v1_drops_superseded_step_keys():
    """The legacy keys must not survive into the forward-compat extra dict."""
    migrated = migrate(copy.deepcopy(_v1_doc()))
    step = migrated["children"][-1]["children"][0]
    assert "workpiece_uids" not in step
    assert "generated_workpiece_uid" not in step


def test_migrate_v1_generated_workpiece_uid_becomes_a_target():
    data = _v1_doc()
    step = data["children"][-1]["children"][0]
    del step["workpiece_uids"]
    step["generated_workpiece_uid"] = "wp-a"

    migrated = migrate(copy.deepcopy(data))

    assert migrated["children"][-1]["children"][0]["part_target_uids"] == [
        "wp-a"
    ]


def test_migrate_v1_round_trips_through_docs():
    """A migrated v1 document loads as a stepwise workflow with its step."""
    from rayforge.core.doc import Doc

    migrated = migrate(copy.deepcopy(_v1_doc()))
    doc = Doc.from_dict(migrated)

    workflow = doc.workflows[0]
    assert type(workflow).__name__ == "StepwiseWorkflow"
    assert workflow.steps[0].part_target_uids == ["wp-a"]
