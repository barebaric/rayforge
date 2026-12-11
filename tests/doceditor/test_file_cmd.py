import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from raygeo.geo import Matrix
from raygeo.ops.state import CoolantMode

from rayforge.core.doc import Doc
from rayforge.core.doc_schema import CURRENT_DOC_SCHEMA_VERSION
from rayforge.core.group import Group
from rayforge.core.import_spec import ImportSpec, LayerImportMode, RunOrder
from rayforge.core.source_asset import SourceAsset
from rayforge.core.source_asset_segment import SourceAssetSegment
from rayforge.core.step import Step
from rayforge.core.step_target import StepTarget
from rayforge.core.stock_asset import StockAsset
from rayforge.core.vectorization_spec import (
    PassthroughSpec,
    TraceSpec,
)
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.editor import DocEditor
from rayforge.doceditor.file_cmd import (
    FileCmd,
    ImportAction,
    PreviewResult,
    _unsupported_coolant_labels,
)
from rayforge.image import (
    ImporterFeature,
    ImportManifest,
    ImportPayload,
    ImportResult,
    LayerInfo,
    ParsingResult,
)
from rayforge.image.assembler import ItemAssembler
from rayforge.image.dxf.importer import DxfImporter
from rayforge.image.gcode.importer import GcodeImporter
from rayforge.image.lightburn.importer import LightBurnImporter
from rayforge.image.registry import importer_registry
from rayforge.image.ruida.importer import RuidaImporter
from rayforge.image.structures import SourceLayerInfo
from rayforge.image.svg.renderer import SVG_RENDERER
from rayforge.machine.models.coordspace import (
    AxisDirection,
    MachineSpace,
    OriginCorner,
)
from rayforge.machine.models.machine import Machine
from rayforge.machine.models.spindle import SpindleHead
from rayforge.shared.tasker.manager import TaskManager


def _step_uids(workflow) -> set[str]:
    return {uid for step in workflow.steps for uid in step.target_uids}


def _part_on_layer(group: Group, layer_id: str) -> WorkPiece:
    """The part of an imported block that came from the given layer."""
    for part in group.all_workpieces:
        segment = part.source_segment
        if segment is not None and segment.layer_id == layer_id:
            return part
    raise AssertionError(f"{group.name} has no part on layer {layer_id}")


@pytest.fixture
def mock_editor(context_initializer):
    """Provides a DocEditor instance with mocked dependencies."""
    task_manager = MagicMock(spec=TaskManager)
    doc = Doc()
    editor = DocEditor(task_manager, context_initializer, doc)
    yield editor
    editor.cleanup()


@pytest.fixture
def file_cmd(mock_editor):
    """Provides a FileCmd instance."""
    return FileCmd(mock_editor, mock_editor.task_manager)


def _doc_with_mill_step():
    """A doc whose active layer workflow holds one mill step."""
    doc = Doc()
    workflow = doc.workflows[0]
    step = Step(typelabel="Mill", name="Mill Step")
    assert workflow is not None
    workflow.add_child(step)
    return doc, step


def _spindle_machine(context, cooling_methods):
    """A machine with a single spindle head supporting the given methods."""
    machine = Machine(context)
    machine.heads.clear()
    head = SpindleHead()
    head.cooling_methods = tuple(cooling_methods)
    machine.add_head(head)
    return machine


def test_unsupported_coolant_labels_without_machine(context_initializer):
    doc, step = _doc_with_mill_step()
    step.set_coolant_method(CoolantMode.MIST)
    assert _unsupported_coolant_labels(doc, None) == []


def test_unsupported_coolant_labels_supported_method(context_initializer):
    doc, step = _doc_with_mill_step()
    machine = _spindle_machine(context_initializer, [CoolantMode.FLOOD])
    step.set_coolant_method(CoolantMode.FLOOD)
    assert _unsupported_coolant_labels(doc, machine) == []


def test_unsupported_coolant_labels_reports_missing_method(
    context_initializer,
):
    doc, step = _doc_with_mill_step()
    machine = _spindle_machine(context_initializer, [CoolantMode.FLOOD])
    step.set_coolant_method(CoolantMode.MIST)
    assert _unsupported_coolant_labels(doc, machine) == ["Mist"]


def test_unsupported_coolant_labels_dedupes(context_initializer):
    doc, step = _doc_with_mill_step()
    step2 = Step(typelabel="Mill", name="Second Mill")
    workflow = doc.workflows[0]
    assert workflow is not None
    workflow.add_child(step2)
    machine = _spindle_machine(context_initializer, [])
    step.set_coolant_method(CoolantMode.FLOOD)
    step2.set_coolant_method(CoolantMode.MIST)
    assert _unsupported_coolant_labels(doc, machine) == ["Flood", "Mist"]


@pytest.fixture
def sample_workpiece():
    """Provides a sample WorkPiece instance."""
    wp = WorkPiece(name="Test WorkPiece")
    wp.set_size(10.0, 20.0)
    return wp


@pytest.fixture
def sample_layer():
    """Provides a sample Layer instance."""
    return Group("Test Layer")


@pytest.fixture
def sample_source_asset():
    """Provides a sample SourceAsset instance."""
    asset = SourceAsset(
        source_file=Path("test.svg"),
        original_data=b"<svg></svg>",
        renderer=SVG_RENDERER,
    )
    return asset


@pytest.fixture
def sample_payload(sample_workpiece, sample_source_asset):
    """Provides a sample ImportPayload instance."""
    return ImportPayload(
        source=sample_source_asset,
        items=[sample_workpiece],
    )


@pytest.fixture
def sample_parse_result():
    """Provides a sample ParsingResult."""
    document_bounds = (0, 0, 10, 10)
    unit_scale = 1.0
    x, _y, w, h = document_bounds
    world_frame = (x * unit_scale, 0.0, w * unit_scale, h * unit_scale)
    return ParsingResult(
        document_bounds=document_bounds,
        native_unit_to_mm=unit_scale,
        is_y_down=True,
        layers=[],
        world_frame_of_reference=world_frame,
        background_world_transform=Matrix.identity(),
    )


@pytest.fixture
def sample_import_result(sample_payload, sample_parse_result):
    """Provides a sample ImportResult."""
    return ImportResult(
        payload=sample_payload, parse_result=sample_parse_result
    )


class TestScanImportFile:
    """Tests for scan_import_file method."""

    def test_scan_delegates_to_importer(self, file_cmd):
        """
        Test that scan_import_file correctly finds and calls the
        importer's scan method.
        """
        svg_bytes = b"<svg></svg>"
        file_path = Path("test.svg")
        mime_type = "image/svg+xml"

        mock_importer_instance = MagicMock()
        mock_manifest = ImportManifest(
            layers=[LayerInfo(id="layer1", name="Layer 1")]
        )
        mock_importer_instance.scan.return_value = mock_manifest

        mock_importer_class = MagicMock()
        mock_importer_class.return_value = mock_importer_instance

        with patch(
            "rayforge.doceditor.file_cmd.importer_registry.get_by_mime_type",
            return_value=mock_importer_class,
        ):
            result = file_cmd.scan_import_file(svg_bytes, file_path, mime_type)

            mock_importer_class.assert_called_once_with(
                data=svg_bytes, source_file=file_path
            )
            mock_importer_instance.scan.assert_called_once()
            assert result is mock_manifest

    def test_scan_no_importer_found(self, file_cmd, caplog):
        """Test scanning a file with no matching importer."""
        some_bytes = b"data"
        file_path = Path("test.unknown")
        mime_type = "application/octet-stream"

        with (
            patch(
                "rayforge.doceditor.file_cmd.importer_registry."
                "get_by_mime_type",
                return_value=None,
            ),
            patch(
                "rayforge.doceditor.file_cmd.importer_registry"
                ".get_by_extension",
                return_value=None,
            ),
        ):
            result = file_cmd.scan_import_file(
                some_bytes, file_path, mime_type
            )

            assert isinstance(result, ImportManifest)
            assert result.title == "test.unknown"
            assert result.warnings == ["Unsupported file type: .unknown"]
            assert "No importer found" in caplog.text

    def test_scan_importer_raises_exception(self, file_cmd, caplog):
        """
        Test that exceptions during the importer's scan are handled
        gracefully.
        """
        svg_bytes = b"<svg></svg>"
        file_path = Path("test.svg")
        mime_type = "image/svg+xml"

        mock_importer_instance = MagicMock()
        mock_importer_instance.scan.side_effect = ValueError("Parsing failed")

        mock_importer_class = MagicMock()
        mock_importer_class.__name__ = "MockSvgImporter"
        mock_importer_class.return_value = mock_importer_instance

        with patch(
            "rayforge.doceditor.file_cmd.importer_registry.get_by_mime_type",
            return_value=mock_importer_class,
        ):
            result = file_cmd.scan_import_file(svg_bytes, file_path, mime_type)

            assert isinstance(result, ImportManifest)
            assert result.title == "test.svg"
            assert result.warnings == [
                "An unexpected error occurred during file analysis."
            ]
            assert "Error scanning file" in caplog.text
            assert "MockSvgImporter" in caplog.text


class TestExtractFirstWorkpiece:
    """Tests for _extract_first_workpiece method."""

    def test_extract_workpiece_from_list(self, file_cmd, sample_workpiece):
        """Test extracting WorkPiece from a list of items."""
        result = file_cmd._extract_first_workpiece([sample_workpiece])

        assert result is sample_workpiece

    def test_extract_workpiece_from_layer(self, file_cmd, sample_workpiece):
        """Test extracting WorkPiece from a Layer's children."""
        layer = Group("Test Layer")
        layer.add_child(sample_workpiece)

        result = file_cmd._extract_first_workpiece([layer])

        assert result is sample_workpiece

    def test_extract_workpiece_from_nested_layer(self, file_cmd):
        """Test extracting WorkPiece from nested Layers."""
        outer_layer = Group("Outer Layer")
        inner_layer = Group("Inner Layer")
        wp = WorkPiece(name="Nested WorkPiece")
        inner_layer.add_child(wp)
        outer_layer.add_child(inner_layer)

        result = file_cmd._extract_first_workpiece([outer_layer])

        assert result is wp

    def test_extract_workpiece_not_found(self, file_cmd, sample_layer):
        """Test returning None when no WorkPiece is found."""
        result = file_cmd._extract_first_workpiece([sample_layer])

        assert result is None

    def test_extract_workpiece_empty_list(self, file_cmd):
        """Test returning None for empty list."""
        result = file_cmd._extract_first_workpiece([])

        assert result is None


class TestCalculateItemsBbox:
    """Tests for _calculate_items_bbox method."""

    def test_calculate_bbox_single_item(self, file_cmd, sample_workpiece):
        """Test calculating bbox for a single item."""
        sample_workpiece.set_size(10.0, 20.0)
        sample_workpiece.pos = (5.0, 10.0)

        result = file_cmd._calculate_items_bbox([sample_workpiece])

        assert result is not None
        _x, _y, w, h = result
        assert w == 10.0
        assert h == 20.0

    def test_calculate_bbox_multiple_items(self, file_cmd):
        """Test calculating bbox for multiple items."""
        wp1 = WorkPiece(name="Item 1")
        wp1.set_size(10.0, 10.0)
        wp1.pos = (0.0, 0.0)

        wp2 = WorkPiece(name="Item 2")
        wp2.set_size(15.0, 15.0)
        wp2.pos = (10.0, 10.0)

        result = file_cmd._calculate_items_bbox([wp1, wp2])

        assert result is not None
        x, y, w, h = result
        assert x == 0.0
        assert y == 0.0
        assert w == 25.0
        assert h == 25.0

    def test_calculate_bbox_empty_list(self, file_cmd):
        """Test returning None for empty list."""
        result = file_cmd._calculate_items_bbox([])

        assert result is None

    def test_calculate_bbox_includes_group_children(self, file_cmd):
        """A group has no geometry of its own; its children define the
        bounding box."""
        wp1 = WorkPiece(name="Item 1")
        wp1.set_size(10.0, 10.0)
        wp1.pos = (0.0, 0.0)
        wp2 = WorkPiece(name="Item 2")
        wp2.set_size(5.0, 5.0)
        wp2.pos = (20.0, 5.0)
        group = Group(name="Block")
        group.set_children([wp1, wp2])

        result = file_cmd._calculate_items_bbox([group])

        assert result == pytest.approx((0.0, 0.0, 25.0, 10.0))


class TestPositionNewlyImportedItems:
    """Tests for _position_newly_imported_items method."""

    def test_position_at_specific_point(self, file_cmd, sample_workpiece):
        """Test positioning items at a specific point."""
        sample_workpiece.set_size(10.0, 20.0)
        sample_workpiece.pos = (0.0, 0.0)
        items = [sample_workpiece]

        file_cmd._position_newly_imported_items(items, (50.0, 100.0))

        assert pytest.approx(45.0) == sample_workpiece.pos[0]
        assert pytest.approx(90.0) == sample_workpiece.pos[1]

    def test_position_multiple_items_same_delta(self, file_cmd):
        """Test that multiple items get the same delta."""
        wp1 = WorkPiece(name="Item 1")
        wp1.set_size(10.0, 10.0)
        wp1.pos = (0.0, 0.0)

        wp2 = WorkPiece(name="Item 2")
        wp2.set_size(15.0, 15.0)
        wp2.pos = (10.0, 10.0)

        items = [wp1, wp2]
        file_cmd._position_newly_imported_items(items, (50.0, 50.0))

        assert pytest.approx(37.5) == wp1.pos[0]
        assert pytest.approx(37.5) == wp1.pos[1]
        assert pytest.approx(47.5) == wp2.pos[0]
        assert pytest.approx(47.5) == wp2.pos[1]

    def test_position_none_uses_fit_and_position(
        self, file_cmd, sample_workpiece
    ):
        """Test that None position triggers fit and position at origin."""
        with patch.object(
            file_cmd, "_position_at_reference_origin"
        ) as mock_fit_position:
            file_cmd._position_newly_imported_items([sample_workpiece], None)

            mock_fit_position.assert_called_once_with([sample_workpiece])


class TestFitAndPositionAtReferenceOrigin:
    """Tests for _position_at_reference_origin method."""

    def test_fit_and_position_no_config(self, file_cmd, sample_workpiece):
        """Test that method returns early when no config is available."""
        with patch("rayforge.doceditor.file_cmd.get_context") as mock_ctx:
            mock_ctx.return_value.config = None

            file_cmd._position_at_reference_origin([sample_workpiece])

    def test_fit_and_position_no_machine(self, file_cmd, sample_workpiece):
        """Test that method returns early when no machine is configured."""
        with patch("rayforge.doceditor.file_cmd.get_context") as mock_ctx:
            mock_ctx.return_value.config.machine = None

            file_cmd._position_at_reference_origin([sample_workpiece])

    def test_fit_and_position_no_bbox(self, file_cmd, sample_workpiece):
        """Test that method returns early when bbox cannot be calculated."""
        with patch.object(
            file_cmd, "_calculate_items_bbox", return_value=None
        ):
            file_cmd._position_at_reference_origin([sample_workpiece])

    def test_fit_and_position_scale_down(self, file_cmd):
        """Test scaling down items that are too large."""
        wp = WorkPiece(name="Large Item")
        wp.set_size(300.0, 200.0)
        wp.pos = (0.0, 0.0)

        with patch("rayforge.doceditor.file_cmd.get_context") as mock_ctx:
            mock_machine = MagicMock()
            mock_machine.axis_extents = (200, 150)
            mock_machine.work_area = (0, 0, 200, 150)
            mock_machine.panel.reference_position_world = (0, 0)
            mock_machine.panel.world_position_from_origin.return_value = (
                0,
                0,
            )
            mock_machine.get_coordinate_space.return_value = MachineSpace(
                origin=OriginCorner.BOTTOM_LEFT,
                x_positive_direction=AxisDirection.POSITIVE_RIGHT,
                y_positive_direction=AxisDirection.POSITIVE_UP,
                extents=(200, 150),
            )
            mock_ctx.return_value.config.machine = mock_machine

            file_cmd._position_newly_imported_items([wp], None)

            bbox = wp.bbox
            assert bbox[2] <= 200
            assert bbox[3] <= 150

    def test_fit_and_position_at_origin(self, file_cmd):
        """Test positioning items at reference origin."""
        wp = WorkPiece(name="Item")
        wp.set_size(50.0, 50.0)
        wp.pos = (0.0, 0.0)

        with patch("rayforge.doceditor.file_cmd.get_context") as mock_ctx:
            mock_machine = MagicMock()
            mock_machine.axis_extents = (200, 150)
            mock_machine.work_area = (0, 0, 200, 150)
            mock_machine.panel.reference_position_world = (10, 20)
            mock_machine.panel.world_position_from_origin.return_value = (
                10,
                20,
            )
            mock_machine.get_coordinate_space.return_value = MachineSpace(
                origin=OriginCorner.BOTTOM_LEFT,
                x_positive_direction=AxisDirection.POSITIVE_RIGHT,
                y_positive_direction=AxisDirection.POSITIVE_UP,
                extents=(200, 150),
            )
            mock_ctx.return_value.config.machine = mock_machine

            file_cmd._position_newly_imported_items([wp], None)

            bbox = wp.bbox
            # Item should be positioned at reference origin (10, 20)
            assert abs(bbox[0] - 10) < 1e-6
            assert abs(bbox[1] - 20) < 1e-6


class TestCommitItemsToDocument:
    """Tests for _commit_items_to_document method."""

    def test_commit_workpiece_to_document(self, file_cmd, sample_workpiece):
        """Test committing a WorkPiece to the document."""
        source = SourceAsset(
            source_file=Path("test.svg"),
            original_data=b"<svg></svg>",
            renderer=SVG_RENDERER,
        )
        filename = Path("test.svg")

        file_cmd._commit_items_to_document(
            [sample_workpiece], source, filename
        )

        assert source.uid in file_cmd._editor.doc.assets
        assert sample_workpiece in (file_cmd._editor.doc.children)

    @staticmethod
    def _imported_workpiece(
        name: str, layer_id: str = "lid"
    ) -> tuple[WorkPiece, "SourceLayerInfo"]:
        wp = WorkPiece(name=name)
        segment = SourceAssetSegment(
            source_asset_uid="asset-uid",
            import_spec=ImportSpec(PassthroughSpec()),
            layer_id=layer_id,
        )
        wp.source_segment = segment
        return wp, SourceLayerInfo(
            layer_id=layer_id, name=name, targets=[StepTarget(wp.uid)]
        )

    @staticmethod
    def _layered_import(
        file_cmd,
        spec: ImportSpec,
        run_order: RunOrder = RunOrder.LAYER_BY_LAYER,
    ) -> tuple[list[WorkPiece], list[SourceLayerInfo], list]:
        """Commits two layers of one file and returns what it built."""
        cut, cut_info = TestCommitItemsToDocument._imported_workpiece(
            "Cut", "cut"
        )
        engrave, engrave_info = TestCommitItemsToDocument._imported_workpiece(
            "Engrave", "engrave"
        )
        cut_info.targets = [StepTarget(cut.uid)]
        engrave_info.targets = [StepTarget(engrave.uid)]
        source = SourceAsset(
            source_file=Path("two-layers.svg"),
            original_data=b"<svg></svg>",
            renderer=SVG_RENDERER,
        )
        # Phase 5 builds the workflow; this mirrors what the pipeline
        # hands the commit path. An import that asks to join an existing
        # workflow contributes none.
        built: list = []
        if spec.layer_import_mode is LayerImportMode.NEW_WORKFLOWS:
            plan = ItemAssembler.plan_workflow(
                [cut, engrave], [cut_info, engrave_info], run_order
            )
            built = [ItemAssembler.create_workflow(plan)]
        workflows = file_cmd._commit_items_to_document(
            [cut, engrave],
            source,
            Path("two-layers.svg"),
            spec=spec,
            source_layers=[cut_info, engrave_info],
            workflows=built,
        )
        return [cut, engrave], [cut_info, engrave_info], workflows

    def test_a_run_order_builds_one_workflow(self, file_cmd):
        spec = ImportSpec(
            PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
        )

        _, _, workflows = self._layered_import(file_cmd, spec)

        doc = file_cmd._editor.doc
        assert len(workflows) == 1
        assert doc.workflows == workflows
        names = [step.name for step in workflows[0].steps]
        assert names == ["Contour Cut", "Contour Engrave"]

    def test_a_run_order_limits_each_step_to_its_layer(self, file_cmd):
        spec = ImportSpec(
            PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
        )

        (cut, engrave), _, (workflow,) = self._layered_import(file_cmd, spec)

        targets = {step.name: step.target_uids for step in workflow.steps}
        assert targets == {
            "Contour Cut": [cut.uid],
            "Contour Engrave": [engrave.uid],
        }

    def test_an_import_always_builds_one_workflow(self, file_cmd):
        """There is no one-workflow-per-layer any more."""
        spec = ImportSpec(
            PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
        )

        _, _, workflows = self._layered_import(file_cmd, spec)

        assert len(workflows) == 1
        assert [step.name for step in workflows[0].steps] == [
            "Contour Cut",
            "Contour Engrave",
        ]

    def test_a_run_order_reuses_the_empty_workflow(self, file_cmd):
        doc = file_cmd._editor.doc
        existing = doc.workflows[0]
        spec = ImportSpec(
            PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
        )

        _, _, (workflow,) = self._layered_import(file_cmd, spec)

        assert workflow is existing
        assert len(doc.workflows) == 1

    def test_a_new_workflow_gets_the_next_name(self, file_cmd):
        """A workflow the import adds follows the document's numbering."""
        doc = file_cmd._editor.doc
        doc.workflows[0].add_step(Step(typelabel="Contour", name="Existing"))
        spec = ImportSpec(
            PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
        )

        _, _, (workflow,) = self._layered_import(file_cmd, spec)

        assert workflow.name == "Workflow 2"

    def test_a_new_workflow_gets_the_documents_setup(self, file_cmd):
        """An imported workflow runs in a setup like every other one."""
        doc = file_cmd._editor.doc
        doc.workflows[0].add_step(Step(typelabel="Contour", name="Existing"))
        spec = ImportSpec(
            PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
        )

        _, _, (workflow,) = self._layered_import(file_cmd, spec)

        assert workflow.setup_uid == doc.setups[0].uid

    def test_undoing_the_import_removes_the_adopted_steps(self, file_cmd):
        """The steps that move into an empty workflow are undoable."""
        doc = file_cmd._editor.doc
        empty = doc.workflows[0]
        spec = ImportSpec(
            PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
        )

        self._layered_import(file_cmd, spec)
        assert len(empty.steps) == 2

        file_cmd._editor.history_manager.undo()

        assert empty.steps == []
        assert doc.all_workpieces == []

    def test_a_layerless_import_joins_the_existing_workflow(self, file_cmd):
        """A file with no layers adds its part to the existing steps."""
        doc = file_cmd._editor.doc
        existing = WorkPiece("Existing")
        doc.add_child(existing)
        existing_step = Step(typelabel="Contour", name="Cut")
        existing_step.set_target_uids([existing.uid])
        doc.workflows[0].add_step(existing_step)
        wp, _info = self._imported_workpiece("Traced", "traced")
        source = SourceAsset(
            source_file=Path("traced.png"),
            original_data=b"\x89PNG",
            renderer=SVG_RENDERER,
        )
        spec = ImportSpec(
            PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
        )

        file_cmd._commit_items_to_document(
            [wp],
            source,
            Path("traced.png"),
            spec=spec,
            source_layers=[],
            workflows=[],
        )

        assert len(doc.workflows) == 1
        assert len(doc.workflows[0].steps) == 1
        assert doc.workflows[0].steps[0].target_uids == [
            existing.uid,
            wp.uid,
        ]

    def test_mapping_to_an_empty_workflow_uses_the_files_steps(self, file_cmd):
        """Mapping keeps the operation the file configured."""
        doc = file_cmd._editor.doc
        wp, info = self._imported_workpiece("Cut", "cut")
        info.settings = {"cut_speed": 321.0}
        plan = ItemAssembler.plan_workflow(
            [wp], [info], RunOrder.LAYER_BY_LAYER
        )
        built = [ItemAssembler.create_workflow(plan)]
        source = SourceAsset(
            source_file=Path("one-layer.svg"),
            original_data=b"<svg></svg>",
            renderer=SVG_RENDERER,
        )
        spec = ImportSpec(
            PassthroughSpec(),
            layer_import_mode=LayerImportMode.MAP_TO_EXISTING,
        )

        (workflow,) = file_cmd._commit_items_to_document(
            [wp],
            source,
            Path("one-layer.svg"),
            spec=spec,
            source_layers=[info],
            workflows=built,
        )

        assert workflow is doc.workflows[0]
        assert len(workflow.steps) == 1
        assert workflow.steps[0].cut_speed == 321.0
        assert workflow.steps[0].target_uids == [wp.uid]

    def test_commit_maps_to_existing(self, file_cmd):
        """Map to Existing assigns parts without renaming the workflow."""
        source = SourceAsset(
            source_file=Path("chaveiros.svg"),
            original_data=b"<svg></svg>",
            renderer=SVG_RENDERER,
        )
        wp, info = self._imported_workpiece("chaveiro")
        spec = ImportSpec(
            PassthroughSpec(),
            layer_import_mode=LayerImportMode.MAP_TO_EXISTING,
        )

        dest = file_cmd._commit_items_to_document(
            [wp],
            source,
            Path("chaveiros.svg"),
            spec=spec,
            source_layers=[info],
        )

        doc = file_cmd._editor.doc
        assert doc.setups[0].name == "Setup 1"
        assert doc.workflows[0].name == "Workflow 1"
        assert dest == [doc.workflows[0]]
        assert wp in doc.children
        assert wp.uid in _step_uids(doc.workflows[0])

    def test_commit_maps_every_layer_to_the_picked_workflow(self, file_cmd):
        """Map to existing means one workflow, named by the user."""
        first, first_info = self._imported_workpiece("first", "one")
        second, second_info = self._imported_workpiece("second", "two")
        spec = ImportSpec(
            PassthroughSpec(),
            layer_import_mode=LayerImportMode.MAP_TO_EXISTING,
        )

        dest = file_cmd._commit_items_to_document(
            [first, second],
            None,
            Path("layers.svg"),
            spec=spec,
            source_layers=[first_info, second_info],
        )

        (workflow,) = file_cmd._editor.doc.workflows
        assert dest == [workflow]
        assert first.uid in _step_uids(workflow)
        assert second.uid in _step_uids(workflow)

    def test_commit_targets_the_group_a_layer_covers(self, file_cmd):
        """A layer that covers a group targets the group, not its parts.

        The layer names the target it covers, and a group is one target,
        so a step targets the group. This is what lets one group span
        several layers' workflows without the group being copied per
        layer.
        """
        first, first_info = self._imported_workpiece("first", "one")
        second, second_info = self._imported_workpiece("second", "two")
        group = Group(name="Block")
        group.set_children([first, second])
        # Each layer covers the group.
        first_info.targets = [StepTarget(group.uid, ("one",))]
        second_info.targets = [StepTarget(group.uid, ("two",))]
        spec = ImportSpec(
            PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
        )
        plan = ItemAssembler.plan_workflow(
            [group], [first_info, second_info], RunOrder.LAYER_BY_LAYER
        )
        built = [ItemAssembler.create_workflow(plan)]

        file_cmd._commit_items_to_document(
            [group],
            None,
            Path("layers.svg"),
            spec=spec,
            source_layers=[first_info, second_info],
            workflows=built,
        )

        doc = file_cmd._editor.doc
        (workflow,) = doc.workflows
        assert group in doc.children
        # Each layer's step targets the group itself.
        assert len(workflow.steps) == 2
        for step in workflow.steps:
            assert group.uid in step.target_uids

    @staticmethod
    def _import_placed_blocks(file_cmd, run_order: RunOrder):
        """Imports a block that draws on two layers and is placed twice.

        The file goes through the importer and the commit path, so the
        result is what the document holds after the user imports it.
        """
        path = (
            Path(__file__).parent.parent
            / "image"
            / "dxf"
            / "block_per_part.dxf"
        )
        spec = ImportSpec(
            PassthroughSpec(),
            layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
            run_order=run_order,
        )
        result = DxfImporter(path.read_bytes(), path).get_doc_items(spec)
        assert result and result.payload
        payload = result.payload
        workflows = file_cmd._commit_items_to_document(
            payload.items,
            payload.source,
            path,
            payload.assets,
            spec,
            payload.source_layers,
            payload.workflows,
        )
        file_cmd._editor.step.add_default_steps_for_workflows(workflows)

        (workflow,) = workflows
        first, second = [
            item
            for item in file_cmd._editor.doc.children
            if isinstance(item, Group)
        ]
        (inside_step, outside_step) = workflow.steps
        assert inside_step.targets == [
            StepTarget(first.uid, ("INSIDE",)),
            StepTarget(second.uid, ("INSIDE",)),
        ]
        assert outside_step.targets == [
            StepTarget(first.uid, ("OUTSIDE",)),
            StepTarget(second.uid, ("OUTSIDE",)),
        ]
        return workflow, first, second

    def test_a_part_by_part_import_finishes_each_block_first(self, file_cmd):
        """Each placed block runs all of its layers before the next one.

        Both layer steps name both blocks, scoped to their own geometry.
        The plan therefore cuts a block's inner and its outer contour and
        only then starts on the next block. The document's empty workflow
        is kept and takes the chosen run order.
        """
        doc = file_cmd._editor.doc
        (blank,) = doc.workflows
        workflow, first, second = self._import_placed_blocks(
            file_cmd, RunOrder.PART_BY_PART
        )

        (inside_step, outside_step) = workflow.steps
        assert workflow.execution_plan() == [
            (inside_step, (_part_on_layer(first, "INSIDE"),)),
            (outside_step, (_part_on_layer(first, "OUTSIDE"),)),
            (inside_step, (_part_on_layer(second, "INSIDE"),)),
            (outside_step, (_part_on_layer(second, "OUTSIDE"),)),
        ]
        assert workflow.RUN_ORDER is RunOrder.PART_BY_PART
        assert (workflow.uid, workflow.name) == (blank.uid, blank.name)

        file_cmd._editor.history_manager.undo()

        (restored,) = doc.workflows
        assert restored is blank
        assert not restored.steps

    def test_a_step_by_step_import_runs_each_layer_on_every_block(
        self, file_cmd
    ):
        """Step by Step still runs one layer on every block first."""
        workflow, first, second = self._import_placed_blocks(
            file_cmd, RunOrder.LAYER_BY_LAYER
        )

        (inside_step, outside_step) = workflow.steps
        assert workflow.execution_plan() == [
            (
                inside_step,
                (
                    _part_on_layer(first, "INSIDE"),
                    _part_on_layer(second, "INSIDE"),
                ),
            ),
            (
                outside_step,
                (
                    _part_on_layer(first, "OUTSIDE"),
                    _part_on_layer(second, "OUTSIDE"),
                ),
            ),
        ]

    def test_commit_preserves_manually_named_workflow(self, file_cmd):
        """Map to Existing keeps the name of a manually renamed
        workflow."""
        doc = file_cmd._editor.doc
        doc.workflows[0].name = "My Workflow"

        source = SourceAsset(
            source_file=Path("chaveiros.svg"),
            original_data=b"<svg></svg>",
            renderer=SVG_RENDERER,
        )
        wp, info = self._imported_workpiece("chaveiro")
        spec = ImportSpec(
            PassthroughSpec(),
            layer_import_mode=LayerImportMode.MAP_TO_EXISTING,
        )

        file_cmd._commit_items_to_document(
            [wp],
            source,
            Path("chaveiros.svg"),
            spec=spec,
            source_layers=[info],
        )

        assert doc.workflows[0].name == "My Workflow"
        assert wp in doc.children

    def test_commit_map_to_existing_is_undoable(self, file_cmd):
        """Undoing the import removes the mapped parts again."""
        source = SourceAsset(
            source_file=Path("chaveiros.svg"),
            original_data=b"<svg></svg>",
            renderer=SVG_RENDERER,
        )
        wp, info = self._imported_workpiece("chaveiro")
        spec = ImportSpec(
            PassthroughSpec(),
            layer_import_mode=LayerImportMode.MAP_TO_EXISTING,
        )

        file_cmd._commit_items_to_document(
            [wp],
            source,
            Path("chaveiros.svg"),
            spec=spec,
            source_layers=[info],
        )

        doc = file_cmd._editor.doc
        assert wp in doc.children
        file_cmd._editor.history_manager.undo()
        assert wp not in doc.children

    def test_commit_new_workflows_reuses_blank_workflow(self, file_cmd):
        """A blank layer reuses its generated workflow for the import."""
        doc = file_cmd._editor.doc
        wp, info = self._imported_workpiece("chaveiro")
        spec = ImportSpec(
            PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
        )

        file_cmd._commit_items_to_document(
            [wp],
            None,
            Path("chaveiros.svg"),
            spec=spec,
            source_layers=[info],
        )

        workflows = doc.workflows
        assert len(workflows) == 1
        assert workflows[0].name == "Workflow 1"
        assert wp in doc.children
        assert wp.uid in _step_uids(workflows[0])

    def test_a_merged_import_adds_to_the_existing_step(self, file_cmd):
        """Joining a workflow keeps its steps and adds the new parts."""
        doc = file_cmd._editor.doc
        existing = WorkPiece("Existing")
        doc.add_child(existing)
        existing_step = Step(typelabel="test")
        existing_step.set_target_uids([existing.uid])
        doc.workflows[0].add_step(existing_step)
        wp, info = self._imported_workpiece("chaveiro")
        spec = ImportSpec(
            PassthroughSpec(),
            layer_import_mode=LayerImportMode.MAP_TO_EXISTING,
        )

        file_cmd._commit_items_to_document(
            [wp],
            None,
            Path("chaveiros.svg"),
            spec=spec,
            source_layers=[info],
        )

        (workflow,) = doc.workflows
        assert _step_uids(workflow) == {existing.uid, wp.uid}


class TestFinalizeImportOnMainThread:
    """Tests for _finalize_import_on_main_thread method."""

    def test_finalize_import(self, file_cmd, sample_payload):
        """Test finalizing import on main thread."""
        filename = Path("test.svg")

        file_cmd._finalize_import_on_main_thread(
            sample_payload, filename, None
        )

        assert sample_payload.source.uid in file_cmd._editor.doc.assets
        assert sample_payload.items[0] in (file_cmd._editor.doc.children)

    def test_finalize_import_does_not_duplicate_parts(
        self, file_cmd, sample_payload
    ):
        """A command line import into a blank document stays in one
        workflow."""
        layer = file_cmd._editor.doc

        file_cmd._finalize_import_on_main_thread(
            sample_payload, Path("test.svg"), None
        )

        assert len(layer.workflows) == 1
        selected = layer.workflows[0].workpieces
        assert selected == [sample_payload.items[0]]

    def test_finalize_mapped_import_adds_default_steps(
        self, file_cmd, sample_payload
    ):
        """A mapped empty workflow gets default steps for its new parts."""
        workflow = file_cmd._editor.doc.workflows[0]
        assert not workflow.steps
        spec = ImportSpec(
            PassthroughSpec(),
            layer_import_mode=LayerImportMode.MAP_TO_EXISTING,
        )

        file_cmd._finalize_import_on_main_thread(
            sample_payload, Path("test.svg"), None, spec
        )

        assert [step.typelabel for step in workflow.steps] == ["Contour"]


class TestPreviewResult:
    """Tests for PreviewResult dataclass."""

    def test_preview_result_creation(self, sample_parse_result):
        """Test creating a PreviewResult instance."""
        result = PreviewResult(
            image_bytes=b"fake png data",
            payload=None,
            parse_result=sample_parse_result,
            aspect_ratio=1.5,
            warnings=["warning 1"],
        )

        assert result.image_bytes == b"fake png data"
        assert result.payload is None
        assert result.parse_result is sample_parse_result
        assert result.aspect_ratio == 1.5
        assert result.warnings == ["warning 1"]

    def test_preview_result_defaults(self):
        """Test PreviewResult default values."""
        result = PreviewResult(
            image_bytes=b"data", payload=None, parse_result=None
        )

        assert result.aspect_ratio == 1.0
        assert result.warnings == []


class TestGeneratePreview:
    """Tests for generate_preview method."""

    @pytest.mark.asyncio
    async def test_generate_preview_success(self, file_cmd):
        """Test successful preview generation."""
        with patch.object(
            file_cmd,
            "_generate_preview_impl",
            return_value=PreviewResult(
                image_bytes=b"png", payload=None, parse_result=None
            ),
        ):
            result = await file_cmd.generate_preview(
                b"data", "test.png", "image/png", ImportSpec(TraceSpec()), 256
            )

            assert result is not None
            assert result.image_bytes == b"png"

    @pytest.mark.asyncio
    async def test_generate_preview_failure(self, file_cmd):
        """Test preview generation failure."""
        with patch.object(
            file_cmd, "_generate_preview_impl", return_value=None
        ):
            result = await file_cmd.generate_preview(
                b"data", "test.png", "image/png", ImportSpec(TraceSpec()), 256
            )

            assert result is None


class TestGeneratePreviewImpl:
    """Tests for _generate_preview_impl method."""

    def test_preview_impl_no_import_result(self, file_cmd):
        """Test preview when importer returns None."""
        with patch(
            "rayforge.image.base_importer.Importer.get_doc_items",
            return_value=None,
        ):
            result = file_cmd._generate_preview_impl(
                b"data", "test.png", "image/png", ImportSpec(TraceSpec()), 256
            )
            assert result is None

    def test_preview_impl_no_workpiece(self, file_cmd, sample_import_result):
        """Test preview when no WorkPiece is found in the payload."""
        sample_import_result.payload.items = []
        with (
            patch(
                "rayforge.image.base_importer.Importer.get_doc_items",
                return_value=sample_import_result,
            ),
            patch.object(
                file_cmd, "_generate_rich_preview_result"
            ) as mock_gen,
        ):
            file_cmd._generate_preview_impl(
                b"data", "test.png", "image/png", ImportSpec(TraceSpec()), 256
            )
            # Should still call the generator, which can handle empty items
            mock_gen.assert_called_once()

    def test_preview_impl_leaves_out_the_run_order(
        self, file_cmd, sample_import_result
    ):
        """A preview draws the parts; it builds no workflow."""
        seen = {}

        def fake_get_doc_items(self, spec=None):
            seen["spec"] = spec
            return sample_import_result

        with (
            patch(
                "rayforge.image.base_importer.Importer.get_doc_items",
                fake_get_doc_items,
            ),
            patch.object(file_cmd, "_generate_rich_preview_result"),
        ):
            file_cmd._generate_preview_impl(
                b"data",
                "test.png",
                "image/png",
                ImportSpec(TraceSpec(), run_order=RunOrder.LAYER_BY_LAYER),
                256,
            )

        assert seen["spec"].run_order is None
        assert isinstance(seen["spec"].vectorization, TraceSpec)


class TestLoadFileAsync:
    """Tests for _load_file_async method."""

    @pytest.mark.asyncio
    async def test_load_file_async_success(
        self, file_cmd, sample_import_result
    ):
        """Test successful async file load."""
        with patch(
            "rayforge.image.base_importer.Importer.get_doc_items",
            return_value=sample_import_result,
        ):
            result = await file_cmd._load_file_async(
                Path("tests") / "image" / "svg" / "o.svg",
                "image/svg+xml",
                None,
            )
            assert result is sample_import_result

    @pytest.mark.asyncio
    async def test_load_file_async_failure(self, file_cmd):
        """Test async file load failure."""
        with patch(
            "rayforge.image.base_importer.Importer.get_doc_items",
            return_value=None,
        ):
            result = await file_cmd._load_file_async(
                Path("tests") / "image" / "svg" / "o.svg",
                "image/svg+xml",
                None,
            )
            assert result is None


class TestLoadFileFromPath:
    """Tests for load_file_from_path method."""

    def test_load_file_adds_task(self, file_cmd):
        """Test that load_file_from_path adds a task to the task manager."""
        filename = Path("test.svg")

        file_cmd.load_file_from_path(filename, "image/svg+xml", None, None)

        file_cmd._task_manager.add_coroutine.assert_called()

    @pytest.mark.asyncio
    async def test_import_warnings_are_shown_as_notification(self, file_cmd):
        result = ImportResult(
            payload=ImportPayload(source=MagicMock(), items=[]),
            parse_result=None,
            warnings=["Some G-code instructions were skipped: G81"],
        )
        send = MagicMock()
        with (
            patch.object(
                file_cmd,
                "_load_file_async",
                AsyncMock(return_value=result),
            ),
            patch.object(file_cmd, "_finalize_import_on_main_thread"),
            patch.object(
                file_cmd._editor.notification_requested, "send", send
            ),
        ):
            file_cmd._task_manager.schedule_on_main_thread.side_effect = (
                lambda fn, *args, **kwargs: fn(*args, **kwargs)
            )
            file_cmd.load_file_from_path(
                Path("part.gcode"), "text/x.gcode", None
            )
            wrapper = file_cmd._task_manager.add_coroutine.call_args.args[0]
            await wrapper(
                MagicMock(),
                Path("part.gcode"),
                "text/x.gcode",
                None,
                None,
            )

        send.assert_called_once()
        message = send.call_args.kwargs["message"]
        assert "G81" in message

    @pytest.mark.asyncio
    async def test_import_errors_are_shown_in_failure_message(self, file_cmd):
        result = ImportResult(
            payload=None,
            parse_result=None,
            errors=["empty.gcode contains no G-code cut moves."],
        )
        send = MagicMock()
        with (
            patch.object(
                file_cmd,
                "_load_file_async",
                AsyncMock(return_value=result),
            ),
            patch.object(
                file_cmd._editor.notification_requested, "send", send
            ),
        ):
            file_cmd._task_manager.schedule_on_main_thread.side_effect = (
                lambda fn, *args, **kwargs: fn(*args, **kwargs)
            )
            file_cmd.load_file_from_path(
                Path("empty.gcode"), "text/x.gcode", None
            )
            wrapper = file_cmd._task_manager.add_coroutine.call_args.args[0]
            await wrapper(
                MagicMock(),
                Path("empty.gcode"),
                "text/x.gcode",
                None,
                None,
            )

        send.assert_called_once()
        assert (
            send.call_args.kwargs["message"]
            == "empty.gcode contains no G-code cut moves."
        )


class TestExportGcodeToPath:
    """Tests for export_gcode_to_path method."""

    def test_export_gcode_failure(self, file_cmd, tmp_path):
        """Test G-code export failure."""
        export_path = tmp_path / "output.gcode"

        with patch.object(
            file_cmd._editor.pipeline, "generate_job_artifact"
        ) as mock_generate:

            def failure_callback(when_done):
                when_done(None, Exception("Export failed"))

            mock_generate.side_effect = failure_callback
            file_cmd.export_gcode_to_path(export_path)

            assert not export_path.exists()


class TestGetImporterInfo:
    """Tests for the get_importer_info method."""

    def test_get_info_by_mime(self, file_cmd):
        """Test finding an importer and its features by MIME type."""
        mock_importer = MagicMock()
        mock_importer.features = {ImporterFeature.DIRECT_VECTOR}
        with patch(
            "rayforge.doceditor.file_cmd.importer_registry.get_by_mime_type",
            return_value=mock_importer,
        ):
            cls, features = file_cmd.get_importer_info(
                Path("f.dxf"), "image/vnd.dxf"
            )
            assert cls is mock_importer
            assert features == {ImporterFeature.DIRECT_VECTOR}

    def test_get_info_by_extension(self, file_cmd):
        """Test fallback to extension matching."""
        mock_importer = MagicMock()
        mock_importer.features = {ImporterFeature.BITMAP_TRACING}
        with (
            patch(
                "rayforge.doceditor.file_cmd.importer_registry."
                "get_by_mime_type",
                return_value=None,
            ),
            patch(
                "rayforge.doceditor.file_cmd.importer_registry"
                ".get_by_extension",
                return_value=mock_importer,
            ),
        ):
            cls, features = file_cmd.get_importer_info(Path("f.png"), None)
            assert cls is mock_importer
            assert features == {ImporterFeature.BITMAP_TRACING}

    def test_get_info_not_found(self, file_cmd):
        """Test case where no importer is found."""
        with (
            patch(
                "rayforge.doceditor.file_cmd.importer_registry."
                "get_by_mime_type",
                return_value=None,
            ),
            patch(
                "rayforge.doceditor.file_cmd.importer_registry"
                ".get_by_extension",
                return_value=None,
            ),
        ):
            cls, features = file_cmd.get_importer_info(
                Path("f.txt"), "text/plain"
            )
            assert cls is None
            assert features == set()

    def test_generic_mime_does_not_shadow_extension(self, file_cmd):
        """
        A .dxf file reported with the generic binary MIME type must be
        routed by its extension, not by the generic match.

        macOS reports files with unrecognized UTIs (e.g. .dxf, .lbrn2)
        as application/octet-stream. If that MIME type won the lookup,
        the file was handed to the RuidaImporter, which parsed the text
        file as a binary Ruida job and produced garbage geometry.
        """
        cls, features = file_cmd.get_importer_info(
            Path("part.dxf"), "application/octet-stream"
        )
        assert cls is DxfImporter
        assert ImporterFeature.LAYER_SELECTION in features

    def test_generic_mime_does_not_shadow_lightburn_extension(self, file_cmd):
        cls, _ = file_cmd.get_importer_info(
            Path("puzzle.lbrn2"), "application/octet-stream"
        )
        assert cls is LightBurnImporter

    def test_ruida_resolves_by_extension_with_generic_mime(self, file_cmd):
        cls, features = file_cmd.get_importer_info(
            Path("job.rd"), "application/octet-stream"
        )
        assert cls is RuidaImporter
        assert ImporterFeature.DIRECT_VECTOR in features


class TestResolveImportMimeType:
    """
    Tests for replacing MIME types that the system database assigns to a
    foreign format with the importer's own type.
    """

    def test_own_mime_wins_for_foreign_type(self, file_cmd):
        assert (
            file_cmd.resolve_import_mime_type(
                Path("bracket.nc"), "application/x-netcdf"
            )
            == "text/x.gcode"
        )

    def test_imported_mime_matches_importer_for_every_extension(
        self, file_cmd
    ):
        for ext in GcodeImporter.extensions:
            mime_type = file_cmd.resolve_import_mime_type(
                Path(f"part{ext}"), "application/octet-stream"
            )
            assert mime_type == "text/x.gcode"

    def test_type_known_to_an_importer_is_kept(self, file_cmd):
        assert (
            file_cmd.resolve_import_mime_type(
                Path("plot.hpgl"), "application/vnd.hp-HPGL"
            )
            == "application/vnd.hp-HPGL"
        )

    def test_unmapped_extension_gets_importer_mime(self, file_cmd):
        assert (
            file_cmd.resolve_import_mime_type(Path("plot.plt"), None)
            == "application/vnd.hp-hpgl"
        )

    def test_matching_type_is_kept(self, file_cmd):
        assert (
            file_cmd.resolve_import_mime_type(
                Path("part.dxf"), "image/vnd.dxf"
            )
            == "image/vnd.dxf"
        )

    def test_missing_type_is_filled_from_extension(self, file_cmd):
        assert (
            file_cmd.resolve_import_mime_type(Path("part.gcode"), None)
            == "text/x.gcode"
        )

    def test_unknown_extension_is_left_alone(self, file_cmd):
        assert (
            file_cmd.resolve_import_mime_type(Path("notes.txt"), "text/plain")
            == "text/plain"
        )


class TestImporterIdentity:
    """Tests for the MIME type recorded in the project file."""

    def test_own_mime_type_is_recorded_not_guessed_type(self):
        result = GcodeImporter(
            b"G21 G90\nG0 X0 Y0\nG1 X10 Y0\nY10\nX0\nY0\n",
            Path("bracket.nc"),
        ).get_doc_items(ImportSpec(PassthroughSpec()))

        assert result is not None and result.payload is not None
        metadata = result.payload.source.metadata
        assert metadata["_importer_class"] == "GcodeImporter"
        assert metadata["_importer_mime"] == "text/x.gcode"

    def test_recorded_mime_type_resolves_after_reload(self):
        result = GcodeImporter(
            b"G21 G90\nG0 X0 Y0\nG1 X10 Y0\n",
            Path("part.tap"),
        ).get_doc_items(ImportSpec(PassthroughSpec()))

        assert result is not None and result.payload is not None
        mime_type = result.payload.source.metadata["_importer_mime"]
        assert importer_registry.get_by_mime_type(mime_type) is GcodeImporter


class TestAnalyzeImportTarget:
    """Tests for analyze_import_target method."""

    def test_analyze_svg(self, file_cmd):
        """Test that SVG files trigger interactive config."""
        path = Path("test.svg")
        mock_importer = MagicMock()
        mock_importer.features = {
            ImporterFeature.DIRECT_VECTOR,
            ImporterFeature.BITMAP_TRACING,
            ImporterFeature.LAYER_SELECTION,
        }
        with patch(
            "rayforge.doceditor.file_cmd.importer_registry.get_by_mime_type",
            return_value=mock_importer,
        ):
            action = file_cmd.analyze_import_target(path, "image/svg+xml")
            assert action == ImportAction.INTERACTIVE_CONFIG

    def test_analyze_png(self, file_cmd):
        """Test that PNG files trigger interactive config."""
        path = Path("test.png")
        mock_importer = MagicMock()
        mock_importer.features = {ImporterFeature.BITMAP_TRACING}
        with patch(
            "rayforge.doceditor.file_cmd.importer_registry.get_by_mime_type",
            return_value=mock_importer,
        ):
            action = file_cmd.analyze_import_target(path, "image/png")
            assert action == ImportAction.INTERACTIVE_CONFIG

    def test_analyze_dxf(self, file_cmd):
        """Test that DXF files trigger interactive config (due to layers)."""
        path = Path("test.dxf")
        mock_importer = MagicMock()
        mock_importer.features = {
            ImporterFeature.DIRECT_VECTOR,
            ImporterFeature.LAYER_SELECTION,
        }

        # Test with explicit mime
        with patch(
            "rayforge.doceditor.file_cmd.importer_registry.get_by_mime_type",
            return_value=mock_importer,
        ):
            action = file_cmd.analyze_import_target(path, "image/vnd.dxf")
            assert action == ImportAction.INTERACTIVE_CONFIG

        # Test extension fallback
        with patch(
            "rayforge.doceditor.file_cmd.importer_registry.get_by_extension",
            return_value=mock_importer,
        ):
            action = file_cmd.analyze_import_target(path, None)
            assert action == ImportAction.INTERACTIVE_CONFIG

    def test_analyze_unsupported(self, file_cmd):
        """Test that unknown files return unsupported."""
        path = Path("test.exe")
        # Ensure no importers match
        with (
            patch(
                "rayforge.doceditor.file_cmd.importer_registry."
                "get_by_mime_type",
                return_value=None,
            ),
            patch(
                "rayforge.doceditor.file_cmd.importer_registry"
                ".get_by_extension",
                return_value=None,
            ),
        ):
            action = file_cmd.analyze_import_target(
                path, "application/octet-stream"
            )
            assert action == ImportAction.UNSUPPORTED


class TestExecuteBatchImport:
    """Tests for execute_batch_import method."""

    def test_execute_batch_import(self, file_cmd):
        """Test that batch import spawns individual load tasks."""
        files = [Path("test1.png"), Path("test2.jpg")]
        spec = ImportSpec(TraceSpec())
        pos = (10.0, 10.0)

        with patch.object(file_cmd, "load_file_from_path") as mock_load:
            file_cmd.execute_batch_import(files, spec, pos)

            assert mock_load.call_count == 2

            # Verify calls
            mock_load.assert_any_call(files[0], "image/png", spec, pos)
            mock_load.assert_any_call(files[1], "image/jpeg", spec, pos)


class TestProjectRoundTrip:
    """Tests for save_project_to_path and load_project_from_path round trip."""

    def _compare_docs(self, doc1, doc2):
        """Compare two documents for equality."""
        assert doc1.uid == doc2.uid
        assert len(doc1.children) == len(doc2.children)
        assert len(doc1.assets) == len(doc2.assets)
        assert len(doc1.asset_order) == len(doc2.asset_order)

    def _compare_workpieces(self, wp1, wp2):
        """Compare two workpieces for equality."""
        assert wp1.uid == wp2.uid
        assert wp1.name == wp2.name
        assert wp1.natural_width_mm == wp2.natural_width_mm
        assert wp1.natural_height_mm == wp2.natural_height_mm
        assert wp1.tabs_enabled == wp2.tabs_enabled
        assert wp1.geometry_provider_uid == wp2.geometry_provider_uid
        assert wp1.source_asset_uid == wp2.source_asset_uid
        assert len(wp1.tabs) == len(wp2.tabs)

    def _compare_groups(self, group1, group2):
        """Compare two groups for equality."""
        assert group1.uid == group2.uid
        assert group1.name == group2.name
        assert len(group1.children) == len(group2.children)

    def _compare_stock_items(self, item1, item2):
        """Compare two stock items for equality."""
        assert item1.uid == item2.uid
        assert item1.name == item2.name
        assert item1.stock_asset_uid == item2.stock_asset_uid
        assert item1.visible == item2.visible

    def _compare_assets(self, asset1, asset2):
        """Compare two assets for equality."""
        assert asset1.uid == asset2.uid
        assert asset1.name == asset2.name
        assert asset1.asset_type_name == asset2.asset_type_name

    def test_round_trip_minimal_project(self, file_cmd, tmp_path):
        """Test round trip for minimal project with single layer."""
        import_file = Path(__file__).parent / "assets" / "minimal_project.ryp"
        export_file = tmp_path / "minimal_export.ryp"

        # Import project
        result = file_cmd.load_project_from_path(import_file)
        assert result is True

        # Export project
        result = file_cmd.save_project_to_path(export_file)
        assert result is True
        assert export_file.exists()

        # Import exported project
        result = file_cmd.load_project_from_path(export_file)
        assert result is True

    def test_round_trip_multiple_layers(self, file_cmd, tmp_path):
        """Test round trip for project with multiple layers."""
        import_file = Path(__file__).parent / "assets" / "multiple_layers.ryp"
        export_file = tmp_path / "multiple_layers_export.ryp"

        # Import project
        result = file_cmd.load_project_from_path(import_file)
        assert result is True

        # The three old layers became workflows in one layer.
        doc = file_cmd._editor.doc
        assert len(doc.setups) == 1
        assert [workflow.name for workflow in doc.workflows] == [
            "Layer 1",
            "Layer 2",
            "Layer 3",
        ]

        # Export project
        result = file_cmd.save_project_to_path(export_file)
        assert result is True
        assert export_file.exists()

        # Import exported project
        result = file_cmd.load_project_from_path(export_file)
        assert result is True

        # Verify workflows after round trip
        doc = file_cmd._editor.doc
        assert len(doc.setups) == 1
        assert [workflow.name for workflow in doc.workflows] == [
            "Layer 1",
            "Layer 2",
            "Layer 3",
        ]

    def test_round_trip_workpieces(self, file_cmd, tmp_path):
        """Test round trip for project with workpieces."""
        import_file = (
            Path(__file__).parent / "assets" / "workpieces_project.ryp"
        )
        export_file = tmp_path / "workpieces_export.ryp"

        # Import project
        result = file_cmd.load_project_from_path(import_file)
        assert result is True

        # Verify workpieces loaded
        workpieces = file_cmd._editor.doc.all_workpieces
        assert len(workpieces) == 2
        assert workpieces[0].name == "Rectangle"
        assert workpieces[1].name == "Circle"

        # Export project
        result = file_cmd.save_project_to_path(export_file)
        assert result is True
        assert export_file.exists()

        # Import exported project
        result = file_cmd.load_project_from_path(export_file)
        assert result is True

        # Verify workpieces after round trip
        workpieces = file_cmd._editor.doc.all_workpieces
        assert len(workpieces) == 2
        assert workpieces[0].natural_width_mm == 10.0
        assert workpieces[1].natural_width_mm == 20.0

    def test_round_trip_groups(self, file_cmd, tmp_path):
        """Test round trip for project with groups."""
        import_file = Path(__file__).parent / "assets" / "groups_project.ryp"
        export_file = tmp_path / "groups_export.ryp"

        # Import project
        result = file_cmd.load_project_from_path(import_file)
        assert result is True

        # Verify groups loaded
        groups = [
            c
            for c in file_cmd._editor.doc.get_descendants()
            if isinstance(c, Group)
        ]
        assert len(groups) == 3

        # Export project
        result = file_cmd.save_project_to_path(export_file)
        assert result is True
        assert export_file.exists()

        # Import exported project
        result = file_cmd.load_project_from_path(export_file)
        assert result is True

        # Verify groups after round trip
        groups = [
            c
            for c in file_cmd._editor.doc.get_descendants()
            if isinstance(c, Group)
        ]
        assert len(groups) == 3

    def test_round_trip_stock(self, file_cmd, tmp_path):
        """Test round trip for project with stock items."""
        import_file = Path(__file__).parent / "assets" / "stock_project.ryp"
        export_file = tmp_path / "stock_export.ryp"

        # Import project
        result = file_cmd.load_project_from_path(import_file)
        assert result is True

        # Verify stock items loaded
        stock_items = file_cmd._editor.doc.stock_items
        assert len(stock_items) == 2
        assert stock_items[0].name == "Plywood Sheet"
        assert stock_items[1].name == "Acrylic Sheet"
        assert stock_items[1].visible is False

        # Verify stock assets loaded
        stock_assets = [
            a
            for a in file_cmd._editor.doc.get_all_assets()
            if isinstance(a, StockAsset)
        ]
        assert len(stock_assets) == 2
        assert stock_assets[0].thickness == 18.0
        assert stock_assets[1].thickness == 5.0

        # Export project
        result = file_cmd.save_project_to_path(export_file)
        assert result is True
        assert export_file.exists()

        # Import exported project
        result = file_cmd.load_project_from_path(export_file)
        assert result is True

        # Verify stock after round trip
        stock_items = file_cmd._editor.doc.stock_items
        assert len(stock_items) == 2
        assert stock_items[1].visible is False

    def test_round_trip_comprehensive(self, file_cmd, tmp_path):
        """Test round trip for comprehensive project with all features."""
        import_file = (
            Path(__file__).parent / "assets" / "comprehensive_project.ryp"
        )
        export_file = tmp_path / "comprehensive_export.ryp"

        # Import project
        result = file_cmd.load_project_from_path(import_file)

        assert result is True

        # Verify comprehensive features loaded
        doc = file_cmd._editor.doc
        assert len(doc.setups) == 1
        assert [workflow.name for workflow in doc.workflows] == [
            "Base Layer",
            "Design Layer",
        ]
        assert len(doc.stock_items) == 2
        assert len(doc.all_workpieces) == 2

        # Export project
        result = file_cmd.save_project_to_path(export_file)
        assert result is True
        assert export_file.exists()

        # Import exported project
        result = file_cmd.load_project_from_path(export_file)
        assert result is True

        # Verify comprehensive features after round trip
        doc = file_cmd._editor.doc
        assert len(doc.setups) == 1
        assert [workflow.name for workflow in doc.workflows] == [
            "Base Layer",
            "Design Layer",
        ]
        assert len(doc.stock_items) == 2
        assert len(doc.all_workpieces) == 2

    def test_round_trip_all_project_files(self, file_cmd, tmp_path):
        """
        Test round trip for all project files in assets directory.
        Skips files that require sketcher addon if not available.
        """
        assets_dir = Path(__file__).parent / "assets"
        project_files = list(assets_dir.glob("*.ryp"))

        assert len(project_files) > 0, "No .ryp files found in assets"

        for project_file in project_files:
            export_file = tmp_path / f"{project_file.stem}_export.ryp"

            # Import project
            result = file_cmd.load_project_from_path(project_file)
            assert result is True, f"Failed to load {project_file.name}"

            # Capture document state before round trip
            doc_dict_before = file_cmd._editor.doc.to_dict()

            # Export project
            result = file_cmd.save_project_to_path(export_file)
            assert result is True, f"Failed to save {project_file.name}"
            assert export_file.exists()

            # Import exported project (round trip)
            result = file_cmd.load_project_from_path(export_file)
            assert result is True, (
                f"Failed to load exported {project_file.stem}"
            )

            # Capture document state after round trip
            doc_dict_after = file_cmd._editor.doc.to_dict()

            # Compare documents as a whole
            assert doc_dict_before == doc_dict_after, (
                f"Document state changed after round trip for "
                f"{project_file.name}"
            )


def test_newer_schema_warns_on_load(file_cmd, tmp_path):
    """Opening a document from a newer app version shows a warning."""
    newer = CURRENT_DOC_SCHEMA_VERSION + 1
    path = tmp_path / "future.ryp"
    path.write_text(
        json.dumps(
            {
                "uid": "future-doc",
                "type": "doc",
                "schema_version": newer,
                "children": [
                    {
                        "uid": "setup-1",
                        "type": "setup",
                        "name": "Setup 1",
                        "stock_uids": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    messages: list[str] = []

    def on_notification(sender, message: str = "", **kwargs):
        messages.append(message)

    file_cmd._editor.notification_requested.connect(
        on_notification, weak=False
    )

    assert file_cmd.load_project_from_path(path)
    assert file_cmd._editor.doc.newer_schema_version == newer
    assert any("newer" in message.lower() for message in messages)
