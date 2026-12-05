from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

import pytest
from raygeo.geo import Geometry, Matrix

from rayforge.core.doc import Doc
from rayforge.core.doc_schema import CURRENT_DOC_SCHEMA_VERSION
from rayforge.core.setup import Setup
from rayforge.core.source_asset import SourceAsset
from rayforge.core.step import Step
from rayforge.core.step_registry import step_registry
from rayforge.core.stock import StockItem
from rayforge.core.stock_asset import StockAsset
from rayforge.core.workflow import Workflow
from rayforge.core.workpiece import WorkPiece
from rayforge.image.registry import renderer_registry
from rayforge.image.svg.renderer import SvgRenderer


@pytest.fixture
def doc():
    """Provides a real Doc instance. No mocks needed."""
    return Doc()


def test_doc_initialization(doc):
    """Verify a new Doc starts with one Setup and one Workflow."""
    assert len(doc.children) == 2
    assert isinstance(doc.children[0], Setup)
    assert len(doc.setups) == 1
    assert len(doc.workflows) == 1
    assert doc.workflows[0].setup is doc.setups[0]
    assert doc.setups[0].name == "Setup 1"
    assert doc.history_manager is not None
    assert doc.source_assets == {}
    assert doc.stock_assets == {}
    assert doc.stock_items == []
    assert doc.get_assets_by_type("sketch") == {}


def test_has_rotary_setup_reflects_setup_flags(doc):
    """has_rotary_setup tracks whether any setup enables rotary."""
    assert doc.has_rotary_setup is False

    doc.setups[0].set_rotary_enabled(True)
    assert doc.has_rotary_setup is True

    doc.setups[0].set_rotary_enabled(False)
    assert doc.has_rotary_setup is False


def test_active_setup_defaults_to_first(doc):
    """A new document follows its first setup."""
    assert doc.active_setup is doc.setups[0]
    assert doc.frame_setup is doc.setups[0]


def test_set_active_setup(doc):
    """Switching the active setup updates canvas framing and notifies."""
    second = Setup("Second")
    doc.add_setup(second)
    changes = []

    def on_doc_updated(sender):
        changes.append(sender)

    doc.updated.connect(on_doc_updated, weak=False)

    doc.set_active_setup(second)

    assert doc.active_setup is second
    assert doc.frame_setup is second
    assert changes == [doc]


def test_active_setup_survives_serialization(doc):
    """The active setup is stored in the document dictionary."""
    second = Setup("Second")
    doc.add_setup(second)
    doc.set_active_setup(second)

    data = doc.to_dict()
    assert data["active_setup_uid"] == second.uid

    restored = Doc.from_dict(data)
    assert restored.active_setup is not None
    assert restored.active_setup.uid == second.uid


def test_removing_the_active_setup_falls_back_to_the_first(doc):
    """Removing the active setup makes the first remaining one active."""
    second = Setup("Second")
    doc.add_setup(second)
    doc.set_active_setup(second)

    doc.remove_child(second)

    assert doc.active_setup is doc.setups[0]


def test_is_default_setup_name():
    """Auto-generated names match the doc's setup naming scheme."""
    assert Doc.is_default_setup_name("Setup")
    assert Doc.is_default_setup_name("Setup 1")
    assert Doc.is_default_setup_name("Setup 42")

    assert not Doc.is_default_setup_name("My Setup")
    assert not Doc.is_default_setup_name("Setup Alpha")
    assert not Doc.is_default_setup_name("Setup-1")


@pytest.mark.parametrize(
    "asset_factory, get_compatibility_dict",
    [
        (
            lambda: StockAsset(name="Test Stock"),
            lambda d: d.stock_assets,
        ),
        (
            lambda: SourceAsset(
                source_file=Path("test.svg"),
                original_data=b"",
                renderer=SvgRenderer(),
            ),
            lambda d: d.source_assets,
        ),
    ],
)
def test_doc_asset_management(doc, asset_factory, get_compatibility_dict):
    """Tests adding, removing, and getting all types of assets."""
    asset1 = asset_factory()
    asset2 = asset_factory()

    # 1. Test adding assets
    doc.add_asset(asset1)
    compatibility_property = get_compatibility_dict(doc)
    assert len(doc.get_all_assets()) == 1
    assert len(compatibility_property) == 1
    assert asset1.uid in compatibility_property

    doc.add_asset(asset2)
    compatibility_property = get_compatibility_dict(doc)
    assert len(doc.get_all_assets()) == 2
    assert len(compatibility_property) == 2

    # 2. Test getting asset by UID
    found_asset = doc.get_asset_by_uid(asset1.uid)
    assert found_asset is asset1
    assert doc.get_asset_by_uid("non-existent-uid") is None

    # 3. Test removing asset
    doc.remove_asset(asset1)
    compatibility_property = get_compatibility_dict(doc)
    assert len(doc.get_all_assets()) == 1
    assert len(compatibility_property) == 1
    assert asset1.uid not in compatibility_property
    assert doc.get_asset_by_uid(asset1.uid) is None

    # 4. Test removing a non-existent asset (should not raise error)
    non_existent_asset = asset_factory()
    doc.remove_asset(non_existent_asset)
    assert len(doc.get_all_assets()) == 1

    # 5. Test that adding a non-IAsset object raises a TypeError
    with pytest.raises(TypeError):
        doc.add_asset("not an asset")


def test_remove_asset_silently(doc):
    """A silent removal skips the updated signal, for commands that
    change several assets and notify once."""
    asset = StockAsset(name="Stock")
    doc.add_asset(asset)
    handler = MagicMock()
    doc.updated.connect(handler)

    doc.remove_asset_by_uid(asset.uid, silent=True)

    assert doc.get_asset_by_uid(asset.uid) is None
    assert asset.uid not in doc.asset_order
    handler.assert_not_called()


def test_doc_stock_items_management(doc):
    """Tests adding, removing, and getting stock items."""
    asset1 = StockAsset(name="Asset 1")
    doc.add_asset(asset1)
    stock1 = StockItem(stock_asset_uid=asset1.uid, name="Stock 1")
    stock2 = StockItem(stock_asset_uid=asset1.uid, name="Stock 2")

    doc.add_child(stock1)
    doc.setups[0].add_stock_uid(stock1.uid)
    assert len(doc.stock_items) == 1
    assert stock1 in doc.stock_items
    assert stock1.parent is doc

    doc.add_child(stock2)
    assert len(doc.stock_items) == 2

    found_stock = doc.get_child_by_uid(stock1.uid)
    assert found_stock is stock1

    assert doc.get_child_by_uid("non-existent") is None

    doc.remove_child(stock1)
    assert len(doc.stock_items) == 1
    assert stock1 not in doc.stock_items
    assert stock1.parent is None


def test_add_setup_fires_descendant_added(doc):
    """Test adding a setup fires descendant_added with the setup as origin."""
    initial_setup_count = len(doc.setups)
    handler = MagicMock()
    doc.descendant_added.connect(handler)

    new_setup = Setup("Setup 2")
    doc.add_setup(new_setup)

    assert len(doc.setups) == initial_setup_count + 1
    handler.assert_called_once_with(
        doc, origin=new_setup, parent_of_origin=doc
    )


def test_remove_setup_fires_descendant_removed(doc):
    """Removing a setup fires descendant_removed with the setup as origin."""
    setup_to_remove = Setup("Setup 2")
    doc.add_setup(setup_to_remove)

    handler = MagicMock()
    doc.descendant_removed.connect(handler)
    doc.remove_setup(setup_to_remove)

    handler.assert_called_once_with(
        doc, origin=setup_to_remove, parent_of_origin=doc
    )


def test_missing_step_types_reports_original_type(doc):
    """
    A step whose class is not registered is reported by its stored
    step type name instead of the generic base Step name.
    """
    step_dict = {
        "uid": "missing-uid",
        "type": "step",
        "step_type": "NonExistentStepClass",
        "name": "Missing Step",
        "matrix": Matrix.identity().to_list(),
        "typelabel": "Unknown Type",
        "visible": True,
        "per_workpiece_transformers_dicts": [],
        "per_step_transformers_dicts": [],
        "children": [],
    }

    workflow = doc.workflows[0]
    workflow.add_step(Step.from_dict(step_dict))

    assert doc.missing_step_types == {"NonExistentStepClass"}


def test_missing_step_types_ignores_the_label(doc):
    """A missing step is reported by its stored type name, not its label.

    The label is display text and is translated, so reporting it would
    name a different string in every language and could not be matched
    against the addon a user is asked to install.
    """
    step_dict = {
        "uid": "legacy-uid",
        "type": "step",
        "step_type": "SomeCustomStep",
        "name": "Old Step",
        "matrix": Matrix.identity().to_list(),
        "typelabel": "SomeCustomStep",
        "visible": True,
        "per_workpiece_transformers_dicts": [],
        "per_step_transformers_dicts": [],
        "children": [],
    }

    workflow = doc.workflows[0]
    workflow.add_step(Step.from_dict(step_dict))

    assert doc.missing_step_types == {"SomeCustomStep"}


def test_missing_step_types_empty_for_registered_steps(doc):
    """
    Steps whose classes are registered are not reported as missing.
    """

    class RegisteredStep(Step):
        @classmethod
        def create(cls, context=None, name=None, **kwargs):
            return cls(typelabel="Registered")

    step_registry.register(RegisteredStep)
    try:
        workflow = doc.workflows[0]
        workflow.add_step(RegisteredStep(typelabel="Registered"))

        assert doc.missing_step_types == set()
    finally:
        step_registry.unregister("RegisteredStep")


def test_descendant_updated_bubbles_up_to_doc(doc):
    """A descendant_updated signal from a Step should bubble up to the Doc."""
    handler = MagicMock()
    doc.descendant_updated.connect(handler)

    workflow = doc.workflows[0]
    assert workflow is not None
    step = Step("Test Step")
    workflow.add_step(step)
    handler.reset_mock()  # Ignore the 'add' event

    # Act
    step.set_cut_speed(2000)

    # Assert
    handler.assert_called_once_with(
        doc, origin=step, parent_of_origin=workflow
    )


def test_descendant_added_bubbles_up_to_doc(doc):
    """A descendant_added signal for a new Step should bubble up to the Doc."""
    handler = MagicMock()
    doc.descendant_added.connect(handler)

    workflow = doc.workflows[0]
    assert workflow is not None
    step = Step("Test Step")

    # Act
    workflow.add_step(step)

    # Assert
    handler.assert_called_once_with(
        doc, origin=step, parent_of_origin=workflow
    )


def test_descendant_removed_bubbles_up_to_doc(doc):
    """A descendant_removed signal for a step should bubble up to the Doc."""
    workflow = doc.workflows[0]
    assert workflow is not None
    step = Step("Test Step")
    workflow.add_step(step)

    handler = MagicMock()
    doc.descendant_removed.connect(handler)

    # Act
    workflow.remove_step(step)

    # Assert
    handler.assert_called_once_with(
        doc, origin=step, parent_of_origin=workflow
    )


def test_doc_serialization_with_source_assets(doc):
    """
    Tests that source assets are serialized correctly into the assets list.
    """
    asset1 = SourceAsset(
        source_file=Path("a.png"),
        original_data=b"abc",
        renderer=SvgRenderer(),
    )
    asset2 = SourceAsset(
        source_file=Path("b.svg"),
        original_data=b"def",
        renderer=SvgRenderer(),
    )
    doc.add_asset(asset1)
    doc.add_asset(asset2)

    data_dict = doc.to_dict()

    assert "assets" in data_dict
    all_assets = data_dict["assets"]
    source_asset_dicts = [a for a in all_assets if a.get("type") == "source"]
    assert len(source_asset_dicts) == 2

    uids_in_dict = {a["uid"] for a in source_asset_dicts}
    assert asset1.uid in uids_in_dict
    assert asset2.uid in uids_in_dict

    # Check structure of a source asset
    asset1_dict = next(a for a in source_asset_dicts if a["uid"] == asset1.uid)
    assert asset1_dict["uid"] == asset1.uid
    assert asset1_dict["source_file"] == "a.png"
    assert asset1_dict["renderer_name"] == "SvgRenderer"


def test_doc_serialization_with_stock(doc):
    """Tests that stock assets and items are serialized correctly."""
    asset1 = StockAsset(name="Asset 1")
    asset1.thickness = 10.0
    doc.add_asset(asset1)
    item1 = StockItem(stock_asset_uid=asset1.uid, name="Item 1")
    doc.add_child(item1)

    data_dict = doc.to_dict()

    assert "assets" in data_dict
    assert len(data_dict["assets"]) == 1
    asset1_dict = data_dict["assets"][0]
    assert asset1_dict["name"] == "Asset 1"
    assert asset1_dict["thickness"] == 10.0
    assert asset1_dict["type"] == "stock"

    assert "children" in data_dict
    # Find the stock item among the children.
    item1_dict = next(
        (c for c in data_dict["children"] if c.get("type") == "stockitem"),
        None,
    )
    assert item1_dict is not None
    assert item1_dict["name"] == "Item 1"
    assert item1_dict["stock_asset_uid"] == asset1.uid


def test_doc_serialization_with_sketches(doc):
    """Tests that the stock assets registry is serialized correctly."""
    asset1 = StockAsset(name="My Stock")
    asset1.thickness = 10.0
    doc.add_asset(asset1)

    data_dict = doc.to_dict()

    assert "assets" in data_dict
    all_assets = data_dict["assets"]
    stock_dicts = [a for a in all_assets if a.get("type") == "stock"]

    assert len(stock_dicts) == 1
    asset1_dict = stock_dicts[0]
    assert asset1_dict["uid"] == asset1.uid
    assert asset1_dict["type"] == "stock"
    assert asset1_dict["name"] == "My Stock"
    assert asset1_dict["thickness"] == 10.0


def test_doc_from_dict_deserialization(doc):
    """Tests deserializing a Doc from a dictionary."""
    doc_dict = {
        "uid": "test-doc-uid",
        "type": "doc",
        "schema_version": CURRENT_DOC_SCHEMA_VERSION,
        "children": [
            {
                "uid": "setup1-uid",
                "type": "setup",
                "name": "Setup 1",
                "stock_uids": [],
            }
        ],
        "assets": [],
    }

    real_from_dict = Setup.from_dict

    def fake_from_dict(data):
        seen.append(data)
        return real_from_dict(data)

    seen = []
    with patch.object(Setup, "from_dict", side_effect=fake_from_dict):
        new_doc = Doc.from_dict(doc_dict)

    assert isinstance(new_doc, Doc)
    assert len(new_doc.setups) == 1
    assert new_doc.get_assets_by_type("sketch") == {}
    assert seen == [
        {
            "uid": "setup1-uid",
            "type": "setup",
            "name": "Setup 1",
            "stock_uids": [],
        }
    ]


def test_doc_from_dict_deserialization_modern_assets():
    """Tests deserializing a Doc with assets in the unified list."""
    doc_dict = {
        "uid": "test-doc-uid",
        "type": "doc",
        "children": [],
        "assets": [
            {
                "uid": "s1",
                "type": "stock",
                "name": "MDF",
                "geometry": {"commands": []},
            },
            {
                "uid": "r1",
                "type": "source",
                "name": "img.svg",
                "source_file": "img.svg",
                "original_data": b"",
                "renderer_name": "SvgRenderer",
            },
        ],
    }

    with patch.object(
        renderer_registry,
        "_renderers",
        {"SvgRenderer": SvgRenderer()},
    ):
        new_doc = Doc.from_dict(doc_dict)

    assert len(new_doc.get_all_assets()) == 2
    assert len(new_doc.stock_assets) == 1
    assert len(new_doc.source_assets) == 1
    assert "s1" in new_doc.stock_assets
    assert "r1" in new_doc.source_assets


def test_doc_deserialization_legacy_stock_format():
    """
    Tests that from_dict correctly handles the old format where stock items
    contained all their data.
    """
    legacy_doc_dict = {
        "uid": "legacy-doc",
        "stock_items": [
            {
                "uid": "stock-item-uid",
                "name": "Old Stock",
                "type": "stockitem",
                "thickness": 3.0,
                "material_uid": "mdf",
                "geometry": {"commands": []},
                "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            }
        ],
    }
    doc = Doc.from_dict(legacy_doc_dict)
    assert len(doc.stock_assets) == 1
    assert len(doc.stock_items) == 1

    item = doc.stock_items[0]
    asset = doc.get_asset_by_uid(item.stock_asset_uid)

    assert item.uid == "stock-item-uid"
    assert isinstance(asset, StockAsset)
    assert asset.name == "Old Stock"
    assert asset.thickness == 3.0
    assert asset.material_uid == "mdf"


def test_doc_deserialization_with_sketches():
    """Tests deserializing a doc that contains stock assets using a mock."""
    stock_data = {
        "uid": "stock-123",
        "type": "stock",
        "name": "Test Stock",
        "geometry": {"commands": []},
    }
    doc_dict = {
        "uid": "test-doc-uid",
        "type": "doc",
        "active_layer_index": 0,
        "children": [],
        "stock_items": [],
        "source_assets": {},
        "stock_assets": {"stock-123": stock_data},
    }

    # Since we don't need to test StockAsset.from_dict here, we can mock it
    with patch(
        "rayforge.core.stock_asset.StockAsset.from_dict"
    ) as mock_stock_from_dict:
        mock_stock = MagicMock(spec=StockAsset)
        mock_stock.uid = "stock-123"
        # The mock needs asset_type_name for get_assets_by_type to work
        mock_stock.asset_type_name = "stock"
        mock_stock_from_dict.return_value = mock_stock

        doc = Doc.from_dict(doc_dict)

        mock_stock_from_dict.assert_called_once_with(stock_data)
        assert len(doc.stock_assets) == 1
        assert "stock-123" in doc.stock_assets
        assert doc.get_asset_by_uid("stock-123") is mock_stock


def test_doc_roundtrip_serialization():
    """Tests that to_dict() and from_dict() produce equivalent objects."""
    # Create a document with setups
    original = Doc()
    original.uid = "test-doc-uid"

    setup4 = Setup("Setup 4")
    original.add_setup(setup4)

    # Add a stock asset
    stock = StockAsset(name="My Test Stock")
    stock.thickness = 10.0
    original.add_asset(stock)

    # Serialize and deserialize
    data = original.to_dict()
    restored = Doc.from_dict(data)

    # Check that the restored object has the same properties
    assert restored.uid == original.uid
    assert len(restored.setups) == len(original.setups)
    assert restored.uid == "test-doc-uid"
    assert len(restored.setups) == 2

    # Check that stock assets were restored
    assert len(restored.stock_assets) == 1
    assert stock.uid in restored.stock_assets
    restored_stock = cast(StockAsset, restored.get_asset_by_uid(stock.uid))
    assert isinstance(restored_stock, StockAsset)
    assert restored_stock.uid == stock.uid
    assert restored_stock.name == "My Test Stock"
    assert restored_stock.thickness == 10.0


def test_doc_from_dict_without_active_layer_index():
    """A flat document loads without active-setup state."""
    doc_dict = {
        "uid": "test-doc-uid",
        "type": "doc",
        "schema_version": CURRENT_DOC_SCHEMA_VERSION,
        "children": [
            {
                "uid": "setup1-uid",
                "type": "setup",
                "name": "Setup 1",
                "stock_uids": [],
            }
        ],
        "stock_items": [],
        "source_assets": {},
        "stock_assets": {},
    }

    doc = Doc.from_dict(doc_dict)

    assert len(doc.setups) == 1
    assert doc.setups[0].uid == "setup1-uid"
    assert len(doc.workflows) == 1
    assert doc.workflows[0].setup is doc.setups[0]


def test_has_result_logic(doc):
    """``has_result`` asks whether any workflow can produce a job.

    It delegates to the workflows, so an enabled step with a resolvable
    target is what counts; hiding a step does not affect it.
    """
    # 1. A new doc has no steps, so no result.
    assert not doc.has_result()

    workflow = doc.workflows[0]

    # 2. An enabled step that needs workpieces has no target yet.
    step = Step(typelabel="test")
    workflow.add_step(step)
    assert not doc.has_result()

    # 3. A step whose target resolves produces a result.
    wp = WorkPiece(name="wp")
    doc.setups[0].add_child(wp)
    step.target_uids = [wp.uid]
    assert doc.has_result()

    # 4. Hiding the step does not remove its work from the job.
    step.set_visible(False)
    assert doc.has_result()
    step.set_visible(True)

    # 5. Disabling it does.
    step.set_enabled(False)
    assert not doc.has_result()

    # 6. A second, enabled step restores the result.
    step2 = Step(typelabel="test2")
    step2.target_uids = [wp.uid]
    workflow.add_step(step2)
    assert doc.has_result()

    # 7. Disabling the workflow as a whole removes it too.
    workflow.set_enabled(False)
    assert not doc.has_result()


def test_from_dict_clears_default_layer():
    """
    Tests that Doc.from_dict removes the default setup created by
    __init__ before populating from the dictionary, and that v0 layer
    dicts are migrated to the flat model.
    """
    doc_dict = {
        "uid": "test-doc-uid",
        "schema_version": 0,
        "children": [
            {
                "uid": "layer1-uid",
                "type": "layer",
                "name": "Loaded Layer 1",
                "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "children": [],
            },
            {
                "uid": "layer2-uid",
                "type": "layer",
                "name": "Loaded Layer 2",
                "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "children": [],
            },
        ],
    }

    # Use real objects instead of mocks for a more robust test
    restored_doc = Doc.from_dict(doc_dict)

    assert len(restored_doc.setups) == 1
    assert restored_doc.setups[0].name == "Layer 1"
    assert "Setup 1" not in [setup.name for setup in restored_doc.setups]
    assert [workflow.name for workflow in restored_doc.workflows] == [
        "Loaded Layer 1",
        "Loaded Layer 2",
    ]
    assert all(
        workflow.setup_uid == restored_doc.setups[0].uid
        for workflow in restored_doc.workflows
    )


def test_from_dict_legacy_layer_stock_item_uid():
    """
    Tests that legacy documents with document-level stock items load
    correctly: the stock moves into the first layer and the layer's
    legacy fields survive in extra for forward compatibility.
    """
    legacy_doc_dict = {
        "uid": "legacy-doc-uid",
        "type": "doc",
        "active_layer_index": 0,
        "assets": [
            {
                "uid": "stock-asset-1",
                "type": "stock",
                "name": "Wood",
                "thickness": 3.0,
            }
        ],
        "children": [
            {
                "uid": "layer-1",
                "type": "layer",
                "name": "Layer with Stock",
                "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "visible": True,
                "stock_item_uid": "stock-item-1",  # Legacy field
                "children": [
                    {
                        "uid": "wf-1",
                        "type": "workflow",
                        "name": "Workflow",
                        "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                        "children": [],
                    }
                ],
            },
            {
                "uid": "stock-item-1",
                "type": "stockitem",
                "name": "Wood Stock",
                "stock_asset_uid": "stock-asset-1",
                "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "visible": True,
            },
        ],
    }

    doc = Doc.from_dict(legacy_doc_dict)

    # Verify document loaded correctly: the stock is owned by the setup.
    assert len(doc.setups) == 1
    assert len(doc.stock_items) == 1

    stock_item = doc.stock_items[0]
    assert stock_item.uid == "stock-item-1"
    assert stock_item.name == "Wood Stock"
    assert doc.setups[0].stock_uids == ["stock-item-1"]

    # The old layer became a workflow with the layer's name.
    workflow = doc.workflows[0]
    assert workflow.uid == "layer-1"
    assert workflow.name == "Layer with Stock"
    assert workflow.setup_uid == doc.setups[0].uid

    # Verify legacy stock_item_uid is preserved in extra for forward
    # compatibility
    assert "stock_item_uid" in workflow.extra
    assert workflow.extra["stock_item_uid"] == "stock-item-1"

    # Verify round-trip serialization preserves the legacy field
    re_serialized = doc.to_dict()
    workflow_dict = next(
        c for c in re_serialized["children"] if c["type"] == "workflow"
    )
    assert "stock_item_uid" in workflow_dict
    assert workflow_dict["stock_item_uid"] == "stock-item-1"


def test_get_laser_uid_for_step_returns_laser_uid(doc):
    workflow = doc.workflows[0]
    step = Step(typelabel="test")
    step.selected_head_uid = "laser-42"
    workflow.add_step(step)

    assert doc.get_laser_uid_for_step(step.uid) == "laser-42"


def test_get_laser_uid_for_step_returns_none_when_no_laser(doc):
    workflow = doc.workflows[0]
    step = Step(typelabel="test")
    workflow.add_step(step)

    assert doc.get_laser_uid_for_step(step.uid) is None


def test_get_laser_uid_for_step_returns_none_for_unknown_uid(doc):
    assert doc.get_laser_uid_for_step("non-existent-uid") is None


def test_get_laser_uid_for_step_finds_step_in_second_workflow(doc):
    workflow1 = doc.workflows[0]
    workflow2 = Workflow("Workflow 2")
    workflow2.setup_uid = doc.setups[0].uid
    doc.add_child(workflow2)

    step1 = Step(typelabel="step1")
    step1.selected_head_uid = "laser-a"
    workflow1.add_step(step1)

    step2 = Step(typelabel="step2")
    step2.selected_head_uid = "laser-b"
    workflow2.add_step(step2)

    assert doc.get_laser_uid_for_step(step2.uid) == "laser-b"


def test_get_workflow_uid_for_step_returns_workflow_uid(doc):
    workflow = doc.workflows[0]
    step = Step(typelabel="test")
    workflow.add_step(step)

    assert doc.get_workflow_uid_for_step(step.uid) == workflow.uid


def test_get_workflow_uid_for_step_returns_none_for_unknown_uid(doc):
    assert doc.get_workflow_uid_for_step("non-existent-uid") is None


def test_get_workflow_uid_for_step_distinguishes_workflows(doc):
    workflow1 = doc.workflows[0]
    workflow2 = Workflow("Workflow 2")
    workflow2.setup_uid = doc.setups[0].uid
    doc.add_child(workflow2)

    step1 = Step(typelabel="step1")
    workflow1.add_step(step1)

    step2 = Step(typelabel="step2")
    workflow2.add_step(step2)

    assert doc.get_workflow_uid_for_step(step1.uid) == workflow1.uid
    assert doc.get_workflow_uid_for_step(step2.uid) == workflow2.uid


def test_unknown_top_level_keys_roundtrip():
    """A field written by a newer build survives an older build's save.

    Child items keep unknown keys in ``extra``; the document does the
    same at its own level, so forward compatibility is symmetric.
    """
    data = Doc().to_dict()
    data["some_future_field"] = {"nested": [1, 2, 3]}

    restored = Doc.from_dict(data)

    assert restored.extra["some_future_field"] == {"nested": [1, 2, 3]}
    assert restored.to_dict()["some_future_field"] == {"nested": [1, 2, 3]}


def test_legacy_asset_dicts_are_migrated():
    """The v1->v2 migration folds the separate asset dicts into one list.

    Loading must use the unified ``assets`` list only; the old
    dictionaries are handled once, in the migration layer.
    """
    data = Doc().to_dict()
    data["schema_version"] = 1
    data["stock_assets"] = {
        "stock-1": {
            "uid": "stock-1",
            "type": "stock",
            "name": "Legacy Stock",
            "geometry": Geometry().to_dict(),
            "thickness": 3.0,
            "material_uid": None,
        }
    }
    data["source_assets"] = {}
    data["sketches"] = {}
    data["assets"] = []

    restored = Doc.from_dict(data)

    assert "stock-1" in restored.stock_assets
    assert "stock_assets" not in restored.to_dict()
    assert "source_assets" not in restored.to_dict()


def test_step_enabled_survives_roundtrip():
    step = Step(typelabel="test")
    step.set_enabled(False)

    restored = Step.from_dict(step.to_dict())

    assert restored.enabled is False
    assert restored.visible is True


def test_legacy_hidden_step_loads_as_disabled():
    """Files written before the split conflated the two flags.

    A step stored as hidden produced no output then, so it must load as
    disabled now; otherwise opening an old project would add work.
    """
    step = Step(typelabel="test")
    data = step.to_dict()
    del data["enabled"]
    data["visible"] = False

    restored = Step.from_dict(data)

    assert restored.visible is False
    assert restored.enabled is False


def test_step_label_is_display_text_not_identity():
    """A translated label must not affect which class a file loads as.

    ``TYPELABEL`` is wrapped in ``_()``, so the label a step carries is
    language-dependent. A file written by a German build stored
    ``"Kontur"`` where an English build stores ``"Contour"``; loading
    must not depend on that string when ``step_type`` is present.
    """
    step_dict = {
        "uid": "x",
        "type": "step",
        "step_type": "SomeCustomStep",
        "name": "s",
        "matrix": Matrix.identity().to_list(),
        "typelabel": "Kontur",
        "visible": True,
        "per_workpiece_transformers_dicts": [],
        "per_step_transformers_dicts": [],
        "children": [],
    }

    restored = Step.from_dict(step_dict)

    # Unknown type: kept as the base class and reported by its stored
    # type name, never by the label.
    assert type(restored) is Step
    assert restored.original_step_type == "SomeCustomStep"
    assert restored.typelabel == "Kontur"


def test_coloring_spans_every_workflow_not_one():
    """An import makes one workflow per source layer.

    Each holds a single step, so coloring per workflow would give every
    layer's step the same first color. Coloring on the document compares
    them against each other instead.
    """
    from rayforge.core.step import Step
    from rayforge.core.workflow import Workflow
    from rayforge.core.workpiece import WorkPiece

    doc = Doc()
    workflows = []
    for index in range(4):
        workflow = Workflow(f"W{index}")
        workflow.setup_uid = doc.setups[0].uid
        workflows.append(workflow)

    for index, workflow in enumerate(workflows):
        doc.add_child(workflow)
        doc.add_child(WorkPiece(f"P{index}"))
        workflow.add_step(Step(typelabel="Contour", name=f"Cut {index}"))

    doc.color_uncolored_steps()

    colors = [w.steps[0].color for w in workflows]
    assert all(colors)
    assert len(set(colors)) == len(colors), f"colors repeat: {colors}"


def test_coloring_leaves_a_step_the_user_colored_alone():
    """A chosen color is not a default, so it must survive."""
    from rayforge.core.step import Step
    from rayforge.core.workpiece import WorkPiece

    doc = Doc()
    workflow = doc.workflows[0]
    doc.add_child(WorkPiece("P"))
    chosen = Step(typelabel="Contour", name="Chosen")
    chosen.set_color("#123456")
    workflow.add_step(chosen)
    fresh = Step(typelabel="Contour", name="Fresh")
    workflow.set_children([chosen, fresh])

    doc.color_uncolored_steps()

    assert chosen.color == "#123456"
    assert fresh.color and fresh.color != "#123456"


def test_coloring_replaces_duplicate_colors_when_asked():
    """An import resolves duplicates; a user's colors survive.

    Two source layers may name the same color. The import asks for
    duplicates to be replaced, because a layer's color describes its
    operation rather than a choice the user made.
    """
    from rayforge.core.step import Step
    from rayforge.core.workpiece import WorkPiece

    doc = Doc()
    first = Step(typelabel="Contour", name="First")
    first.set_color("#123456")
    second = Step(typelabel="Contour", name="Second")
    second.set_color("#123456")
    doc.workflows[0].add_child(first)
    doc.workflows[0].add_child(second)
    doc.add_child(WorkPiece("P"))

    doc.color_uncolored_steps(replace_duplicates=True)

    assert first.color == "#123456"
    assert second.color != "#123456"


def test_coloring_reports_the_change_so_rows_repaint():
    """A silent write leaves the tree showing the color from before.

    The rows read this through signals, so a plain attribute write is
    invisible to them; the setter is what makes the tree redraw.
    """
    from rayforge.core.step import Step
    from rayforge.core.workpiece import WorkPiece

    doc = Doc()
    doc.add_child(WorkPiece("P"))
    step = Step(typelabel="Contour", name="S")
    # Attached before the document sees it, so nothing colored it yet.
    doc.workflows[0].add_child(step)
    step.color = None

    seen = []

    def _record(sender, **kwargs):
        seen.append(kwargs)

    # weak=False: a lambda here is collected before the signal fires.
    doc.descendant_updated.connect(_record, weak=False)

    doc.color_uncolored_steps()

    assert step.color
    assert seen, "coloring must emit an update so the tree refreshes"
