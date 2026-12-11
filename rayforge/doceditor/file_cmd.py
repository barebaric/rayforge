import asyncio
import json
import logging
import mimetypes
import warnings
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from gettext import gettext as _
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Optional,
    cast,
)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    import pyvips

from blinker import Signal
from raygeo.geo import Geometry, Matrix
from raygeo.geo.types import Point, Rect
from raygeo.ops.state import CoolantMode

from ..context import get_context
from ..core.doc import Doc
from ..core.doc_schema import CURRENT_DOC_SCHEMA_VERSION
from ..core.group import Group
from ..core.import_spec import ImportSpec, LayerImportMode
from ..core.item import DocItem, IContentItem
from ..core.setup import Setup
from ..core.source_asset import SourceAsset
from ..core.step import Step
from ..core.step_target import StepTarget, merge_targets
from ..core.undo import ChangePropertyCommand, ListItemCommand
from ..core.vectorization_spec import TraceSpec
from ..core.workflow import Workflow, default_workflow
from ..core.workpiece import WorkPiece
from ..image import (
    Importer,
    ImporterFeature,
    ImportManifest,
    exporter_registry,
    importer_registry,
)
from ..image.assembler import ItemAssembler
from ..image.base_exporter import Exporter
from ..image.coreldraw.exporter import (
    CorelDrawExporter,
    MultiGeometryCorelDrawExporter,
)
from ..image.dxf.exporter import (
    GeometryDxfExporter,
    MultiGeometryDxfExporter,
)
from ..image.structures import (
    ImportPayload,
    ImportResult,
    ParsingResult,
    SourceLayerInfo,
)
from ..image.svg.exporter import (
    GeometrySvgExporter,
    MultiGeometrySvgExporter,
)
from ..pipeline.artifact import JobArtifact
from ..pipeline.artifact.handle import BaseArtifactHandle
from .layout.align import PositionAtStrategy
from .workflow_cmd import ReplaceWorkflowCommand

if TYPE_CHECKING:
    from ..core.asset import IAsset
    from ..doceditor.editor import DocEditor
    from ..machine.models.machine import Machine
    from ..shared.tasker.manager import TaskManager


logger = logging.getLogger(__name__)


_COOLANT_MODE_LABELS = {
    CoolantMode.FLOOD: _("Flood"),
    CoolantMode.MIST: _("Mist"),
}


def _unsupported_coolant_labels(
    doc: "Doc", machine: Optional["Machine"]
) -> list[str]:
    """Human-readable labels of coolant methods used by the doc's steps
    that the current machine does not support."""
    if machine is None:
        return []
    unsupported: set[CoolantMode] = set()
    for step in doc.steps:
        unsupported.update(step.get_unsupported_coolant_methods(machine))
    ordered = sorted(unsupported, key=lambda m: m.value)
    return [_COOLANT_MODE_LABELS[m] for m in ordered]


def _targets_by_uid(items: list[DocItem]) -> dict[str, IContentItem]:
    """The targets in the given tree, keyed by uid.

    A target is a WorkPiece or a Group, whether it sits at the top level
    or deep inside a group.
    """
    by_uid: dict[str, IContentItem] = {}
    stack = list(items)
    while stack:
        item = stack.pop()
        if isinstance(item, (WorkPiece, Group)):
            by_uid[item.uid] = item
        stack.extend(item.children)
    return by_uid


@dataclass
class PreviewResult:
    """
    Result of a preview generation operation.
    Contains the rendered image bytes, the document items to display, and the
    parsing context needed for correct rendering.
    """

    image_bytes: bytes
    payload: ImportPayload | None
    parse_result: ParsingResult | None  # Context for rendering
    aspect_ratio: float = 1.0
    warnings: list[str] = field(default_factory=list)
    content_bounds: Rect | None = None


class ImportAction(Enum):
    """Determines the workflow required to import a specific file."""

    DIRECT_LOAD = auto()
    INTERACTIVE_CONFIG = auto()
    UNSUPPORTED = auto()


@dataclass
class _CommitPlan:
    """What an import adds to the document, as undoable commands.

    Resolving where imported content goes must not change the document:
    the caller runs every entry as a command inside one history
    transaction, so a single undo removes the whole import.

    Attributes:
        pairs: (owner, item) additions, for items and whole workflows.
        steps: (workflow, step) additions, for steps that move into an
               existing workflow.
        targets: (step, targets) target-list changes.
        replacements: (old, new) workflow swaps, for an empty workflow
                      that changes its run order to take an import.
        workflows: The workflows that received imported content.
    """

    pairs: list[tuple[DocItem, DocItem]] = field(default_factory=list)
    steps: list[tuple[Workflow, Step]] = field(default_factory=list)
    targets: list[tuple[Step, list[StepTarget]]] = field(default_factory=list)
    replacements: list[tuple[Workflow, Workflow]] = field(default_factory=list)
    workflows: list[Workflow] = field(default_factory=list)


class FileCmd:
    """Handles file import and export operations."""

    def __init__(
        self,
        editor: "DocEditor",
        task_manager: "TaskManager",
    ):
        self._editor = editor
        self._task_manager = task_manager
        self.gcode_exported = Signal()

    def get_importer_info(
        self, file_path: Path, mime_type: str | None
    ) -> tuple[type[Importer] | None, set[ImporterFeature]]:
        """
        Finds the importer for a file and returns its class and feature set.

        A generic MIME type carries no format information, so it never
        shadows a match by file extension.
        """
        if not mime_type:
            mime_type, _ = mimetypes.guess_type(file_path)

        importer_cls = None
        if mime_type and mime_type != "application/octet-stream":
            importer_cls = importer_registry.get_by_mime_type(mime_type)

        if not importer_cls and file_path.suffix:
            importer_cls = importer_registry.get_by_extension(
                file_path.suffix.lower()
            )

        if importer_cls:
            return importer_cls, importer_cls.features
        return None, set()

    def analyze_import_target(
        self, file_path: Path, mime_type: str | None = None
    ) -> ImportAction:
        """
        Analyzes a file path (and optional mime type) to determine how it
        should be imported.
        """
        importer_cls, features = self.get_importer_info(file_path, mime_type)

        if not importer_cls:
            return ImportAction.UNSUPPORTED

        # Any format that can be traced OR has selectable layers needs an
        # interactive dialog.
        if (
            ImporterFeature.BITMAP_TRACING in features
            or ImporterFeature.LAYER_SELECTION in features
        ):
            return ImportAction.INTERACTIVE_CONFIG

        return ImportAction.DIRECT_LOAD

    def scan_import_file(
        self, file_bytes: bytes, file_path: Path, mime_type: str
    ) -> ImportManifest:
        """
        Lightweight scan of a file to extract metadata without full processing.
        """
        importer_cls, _ = self.get_importer_info(file_path, mime_type)

        if not importer_cls:
            logger.warning(
                f"No importer found for mime type '{mime_type}' or "
                f"extension '{file_path.suffix}' during scan."
            )
            return ImportManifest(
                title=file_path.name,
                warnings=[f"Unsupported file type: {file_path.suffix}"],
            )

        try:
            importer_instance = importer_cls(
                data=file_bytes, source_file=file_path
            )
            manifest = importer_instance.scan()
            return manifest
        except Exception:
            logger.exception(
                f"Error scanning file {file_path.name} with "
                f"{importer_cls.__name__}"
            )
            return ImportManifest(
                title=file_path.name,
                warnings=[
                    "An unexpected error occurred during file analysis."
                ],
            )

    async def generate_preview(
        self,
        file_bytes: bytes,
        filename: str,
        mime_type: str,
        spec: ImportSpec,
        preview_size_px: int,
    ) -> PreviewResult | None:
        """
        Generates a preview image and vector payload for the import dialog.
        Runs the heavy image processing in a background thread.
        """
        return await asyncio.to_thread(
            self._generate_preview_impl,
            file_bytes,
            filename,
            mime_type,
            spec,
            preview_size_px,
        )

    def _generate_preview_impl(
        self,
        file_bytes: bytes,
        filename: str,
        mime_type: str,
        spec: ImportSpec,
        preview_size_px: int,
    ) -> PreviewResult | None:
        """Blocking implementation of preview generation.

        A preview draws the parts the import makes, so it runs without
        the spec's run order: the workflow it would build is not shown,
        and the parts are the same either way.
        """
        spec = replace(spec, run_order=None)
        importer_cls, _ = self.get_importer_info(Path(filename), mime_type)
        if not importer_cls:
            return None

        try:
            importer = importer_cls(
                data=file_bytes, source_file=Path(filename)
            )
            import_result = importer.get_doc_items(spec)

            if not import_result:
                return None

            # Even if no items were created, we might still be able to show a
            # preview of the source asset (e.g., an empty DXF).
            if not import_result.payload or not import_result.payload.items:
                logger.warning(
                    f"Import of '{filename}' produced no document items, "
                    "but attempting to generate a preview."
                )

            return self._generate_rich_preview_result(
                import_result, file_bytes, spec, preview_size_px
            )

        except Exception:
            logger.exception("Failed to generate import preview")
            return None

    def _generate_rich_preview_result(
        self,
        import_result: ImportResult,
        original_file_bytes: bytes,
        spec: ImportSpec,
        preview_size_px: int,
    ) -> PreviewResult | None:
        """
        Generates the final PreviewResult from a rich ImportResult.
        This is the new central logic for creating preview bitmaps.
        """
        payload = import_result.payload
        parse_result = import_result.parse_result
        vectorization = spec.vectorization

        if not payload or not parse_result:
            return None

        renderer = payload.source.renderer
        if not renderer:
            return None

        # 1. Generate high-res base image for the background by delegating
        # to the source's specialized renderer.
        vips_image = None
        content_bounds = None
        target_dim = 2048  # Target for the longest edge of the hi-res preview

        _, _, w_native, h_native = parse_result.document_bounds
        if w_native <= 1e-9 or h_native <= 1e-9:
            # If there's no page size, we can't render a background.
            # This is not necessarily an error; a file might have vector
            # content but no defined canvas.
            pass
        else:
            aspect = w_native / h_native
            if aspect >= 1.0:
                render_width = target_dim
                render_height = max(1, int(target_dim / aspect))
            else:
                render_height = target_dim
                render_width = max(1, int(target_dim * aspect))

            vips_image = renderer.render_preview_image(
                import_result, render_width, render_height
            )

        # 2. Calculate content bounds for vector overlays from the
        # intermediate vectorization result.
        if import_result.vectorization_result:
            all_geos = Geometry()
            for geo in (
                import_result.vectorization_result.geometries_by_layer.values()
            ):
                if geo:
                    all_geos.extend(geo)

            if not all_geos.is_empty():
                min_x, min_y, max_x, max_y = all_geos.rect()
                content_bounds = (min_x, min_y, max_x, max_y)

        # 3. Create a thumbnail for the UI.
        if not vips_image:
            # A file may hold nothing but vectors, in which case there is
            # no background to render. Transparent, so the dialog's
            # checkerboard shows through and only the vectors are drawn.
            if payload and payload.items:
                vips_image = pyvips.Image.black(
                    preview_size_px, preview_size_px, bands=4
                )
            else:
                return None  # No background and no items, nothing to show.

        aspect_ratio = (
            vips_image.width / vips_image.height if vips_image.height else 1.0
        )
        preview_vips = vips_image.thumbnail_image(
            preview_size_px, height=preview_size_px, size="both"
        )

        if isinstance(vectorization, TraceSpec) and vectorization.invert:
            bands = preview_vips.bands
            if bands == 2:
                background = [255]
            elif bands == 4:
                background = [255, 255, 255]
            else:
                background = [255, 255, 255]
            preview_vips = preview_vips.flatten(background=background).invert()

        png_bytes = preview_vips.pngsave_buffer()

        return PreviewResult(
            image_bytes=png_bytes,
            payload=payload,
            parse_result=parse_result,
            aspect_ratio=aspect_ratio,
            content_bounds=content_bounds,
        )

    def _extract_first_workpiece(
        self, items: list[DocItem]
    ) -> WorkPiece | None:
        """Recursively extract the first WorkPiece from a list of items."""
        for item in items:
            if isinstance(item, WorkPiece):
                return item
            if hasattr(item, "children"):
                res = self._extract_first_workpiece(item.children)
                if res:
                    return res
        return None

    async def _load_file_async(
        self,
        filename: Path,
        mime_type: str | None,
        spec: ImportSpec | None,
    ) -> ImportResult | None:
        """
        Runs the blocking import function in a background thread and returns
        the resulting rich ImportResult.
        """
        importer_cls, _ = self.get_importer_info(filename, mime_type)
        if not importer_cls:
            return None

        file_data = filename.read_bytes()
        importer = importer_cls(file_data, source_file=filename)
        return await asyncio.to_thread(importer.get_doc_items, spec)

    def resolve_import_mime_type(
        self, file_path: Path, mime_type: str | None
    ) -> str | None:
        """
        Returns the MIME type that identifies `mime_type` to an importer.

        System databases map some extensions to a foreign type, such as
        `.nc` (NetCDF) or `.tap` (a bitmap), which hides the importer
        the extension is meant for. When the given type is not one that
        any importer reads but the extension does resolve to an
        importer, that importer's own MIME type is used instead.

        Args:
            file_path: Path of the file being imported.
            mime_type: The MIME type guessed or reported for the file.

        Returns:
            The MIME type to hand to the import pipeline.
        """
        if mime_type and importer_registry.get_by_mime_type(mime_type):
            return mime_type

        if not file_path.suffix:
            return mime_type

        importer_cls = importer_registry.get_by_extension(
            file_path.suffix.lower()
        )
        if not importer_cls:
            return mime_type

        native_mime = importer_cls.own_mime_type()
        if not native_mime:
            return mime_type

        logger.info(
            f"Replacing foreign MIME type '{mime_type}' of "
            f"{file_path.name} with '{native_mime}'"
        )
        return native_mime

    def _position_newly_imported_items(
        self,
        items: list[DocItem],
        position_mm: Point | None,
    ):
        """
        Applies transformations to newly imported items, either positioning
        them at a specific point or fitting and centering them.
        This method modifies the items' matrices in-place.
        """
        logger.debug(
            f"_position_newly_imported_items: position_mm={position_mm}, "
            f"items={len(items)}"
        )

        # The imported items are WorkPieces; transform them directly.
        content_to_transform = list(items)
        if not content_to_transform:
            return

        scale_factor = self._scale_to_fit_if_oversized(content_to_transform)

        if position_mm:
            # Note: PositionAtStrategy needs the top-level items to calculate
            # the current group position correctly.
            strategy = PositionAtStrategy(items=items, position_mm=position_mm)
            deltas = strategy.calculate_deltas()
            if deltas:
                # All items get the same delta matrix to move the group
                delta_matrix = next(iter(deltas.values()))
                # Apply the delta to the actual content, not the containers.
                for item in content_to_transform:
                    item.matrix = delta_matrix @ item.matrix

                target_x, target_y = position_mm
                logger.info(
                    f"Positioned {len(content_to_transform)} imported "
                    f"item(s) at ({target_x:.2f}, {target_y:.2f}) mm"
                )
        else:
            self._position_at_reference_origin(content_to_transform)

        if scale_factor < 1.0:
            self._show_scale_down_notification(
                content_to_transform, scale_factor
            )

    def _resolve_destinations(
        self,
        items: list[DocItem],
        workflows: list[Workflow],
        mode: LayerImportMode,
        source_layers: list[SourceLayerInfo] | None = None,
        target_workflow_uid: str | None = None,
    ) -> _CommitPlan:
        """
        Plan where the imported items and workflows go.

        The pipeline has already built the workflow an import contributes
        when one was asked for. This decides only where it goes, which is
        the document's decision rather than the file's:

        - a built workflow is added to the document as it is
        - otherwise the imported targets join an existing workflow, and
          the machine's recipes fill in the steps the file left
          unconfigured

        Nothing is changed here; the caller runs the plan inside one
        history transaction.

        Returns the plan: item and workflow additions, step moves, target
        changes, and the workflows that received imported items.
        """
        doc = self._editor.doc
        target_setup = doc.setups[0]
        plan = _CommitPlan(pairs=[(doc, item) for item in items])
        built = [workflow for workflow in workflows if workflow.steps]
        if mode is LayerImportMode.MAP_TO_EXISTING:
            plan.workflows = [
                self._merge_into_existing(
                    plan,
                    target_setup,
                    items,
                    source_layers,
                    target_workflow_uid,
                    built,
                )
            ]
            return plan
        if built:
            plan.workflows = self._adopt_workflows(
                doc, plan, target_setup, built
            )
            return plan
        plan.workflows = [self._flatten(plan, target_setup, items)]
        return plan

    @staticmethod
    def _adopt_workflows(
        doc: Doc,
        plan: _CommitPlan,
        target_setup: Setup,
        workflows: list[Workflow],
    ) -> list[Workflow]:
        """Adds the imported workflows to the document.

        A document that starts with an empty workflow keeps it: the
        import's steps move into it rather than leaving an empty
        workflow behind and adding a second one. The kept workflow takes
        the run order the import built its steps for, so the order chosen
        in the import dialog holds on a new document as well. The moves
        and the swap are part of the plan, so undoing the import takes
        the steps out and puts the empty workflow back.
        """
        empty = [wf for wf in doc.workflows if not wf.steps]
        adopted: list[Workflow] = []
        reserved: list[str] = []
        for workflow in workflows:
            if workflow.setup_uid is None:
                workflow.setup_uid = target_setup.uid
            if empty:
                target = empty.pop(0)
                if target.RUN_ORDER is not workflow.RUN_ORDER:
                    converted = type(workflow).from_workflow(target)
                    plan.replacements.append((target, converted))
                    target = converted
                for step in list(workflow.steps):
                    plan.steps.append((target, step))
                adopted.append(target)
            else:
                workflow.name = doc.next_workflow_name(reserved)
                reserved.append(workflow.name)
                plan.pairs.append((doc, workflow))
                adopted.append(workflow)
        return adopted

    @staticmethod
    def _iter_targets(items: list[DocItem]) -> list[IContentItem]:
        """The targets contained in the given top-level items.

        A target is a WorkPiece or a Group, and a group is returned as
        itself rather than being flattened into its parts, which is what
        lets a step target the group.
        """
        targets: list[IContentItem] = []
        for item in items:
            if isinstance(item, (WorkPiece, Group)):
                targets.append(item)
        return targets

    @classmethod
    def _group_by_source_layer(
        cls,
        items: list[DocItem],
        source_layers: list[SourceLayerInfo] | None = None,
    ) -> dict[str | None, list[IContentItem]]:
        """Groups imported targets by the source layer that covers them.

        The assembler already resolved which targets each layer covers,
        and a target may be covered by several layers, so a target is
        listed under every layer that names it. A target is a WorkPiece
        or a Group; a group is listed as itself, so a step targets the
        group rather than each part inside it.

        Importers that report no layers fall back to the part's own
        segment, which is how a single-layer import has always worked.
        """
        if source_layers:
            by_layer = cls._targets_by_declared_layer(items, source_layers)
            if by_layer:
                return by_layer
        return cls._targets_by_segment(items)

    @staticmethod
    def _targets_by_declared_layer(
        items: list[DocItem],
        source_layers: list[SourceLayerInfo],
    ) -> dict[str | None, list[IContentItem]]:
        """What each source layer says it covers, resolved to items.

        A uid a layer names that no longer exists is skipped, which is
        what a target that a delete removed looks like.
        """
        by_uid = _targets_by_uid(items)
        by_layer: dict[str | None, list[IContentItem]] = {}
        for info in source_layers:
            targets = [
                by_uid[target.uid]
                for target in info.targets
                if target.uid in by_uid
            ]
            if targets:
                by_layer[info.layer_id] = targets
        return by_layer

    @classmethod
    def _targets_by_segment(
        cls, items: list[DocItem]
    ) -> dict[str | None, list[IContentItem]]:
        """Membership from a part's own segment, for importers without
        layers.

        A part's segment names the layer it was imported from, which is
        the single-layer case every importer has always been able to
        express.
        """
        by_layer: dict[str | None, list[IContentItem]] = {}
        for target in cls._iter_targets(items):
            if not isinstance(target, WorkPiece):
                continue
            segment = target.source_segment
            layer_id = segment.layer_id if segment else None
            by_layer.setdefault(layer_id, []).append(target)
        return by_layer

    @staticmethod
    def _layer_import_mode(spec: ImportSpec | None) -> LayerImportMode:
        """Returns the layer import mode of the given spec."""
        mode = LayerImportMode.NEW_WORKFLOWS
        if spec is not None:
            mode = spec.layer_import_mode
        return mode

    @staticmethod
    def _target_workflow_uid(spec: ImportSpec | None) -> str | None:
        """Returns the workflow an import adds to, if one was picked."""
        if spec is not None:
            return spec.target_workflow_uid
        return None

    def _build_steps_for(
        self,
        info: SourceLayerInfo | None,
        targets: list[IContentItem],
    ) -> list[Step]:
        """Builds steps for an import, detached from any document.

        A layer with importer settings gives its step those settings.
        Without them the step follows the machine's recipes, which the
        document stage fills in. The steps are built on a scratch
        workflow so the caller can add them through the undo history.
        """
        scratch = default_workflow("temporary")
        if info is not None and info.settings:
            ItemAssembler.apply_settings_to_workflow(
                scratch,
                info.name,
                info.settings,
                name_is_color=info.name_is_color,
                layer_id=info.layer_id,
            )
        else:
            self._editor.step.add_default_steps_for_workflow(scratch, targets)
        steps = list(scratch.steps)
        scratch.set_children([])
        return steps

    @staticmethod
    def _plan_assign(
        plan: _CommitPlan,
        steps: list[Step],
        targets: list[IContentItem],
    ) -> None:
        """Plans adding the imported targets to each step's target list.

        The existing targets keep their scopes. An imported target is
        unscoped: mapping to an existing workflow means its operations run
        the new geometry, and the steps have no source-layer identity to
        scope it by.
        """
        imported = [StepTarget(target.uid) for target in targets]
        for step in steps:
            merged = merge_targets([*step.targets, *imported])
            if merged != step.targets:
                plan.targets.append((step, merged))

    def _imported_targets(
        self,
        items: list[DocItem],
        source_layers: list[SourceLayerInfo] | None,
    ) -> list[IContentItem]:
        """The imported targets, as the source layers name them.

        A layer can cover parts inside a group, which naming only the
        top-level items would miss. An importer that reports no layers
        falls back to the items themselves.
        """
        if source_layers:
            grouped = self._group_by_source_layer(items, source_layers)
            targets = [target for each in grouped.values() for target in each]
            if targets:
                return list(dict.fromkeys(targets))
        return self._iter_targets(items)

    def _merge_into_existing(
        self,
        plan: _CommitPlan,
        target_setup: Setup,
        items: list[DocItem],
        source_layers: list[SourceLayerInfo] | None,
        target_workflow_uid: str | None,
        built_workflows: list[Workflow],
    ) -> Workflow:
        """Adds the imported items to one workflow of the document.

        The user picks the workflow in the import dialog; when none was
        picked the parts go to the document's first workflow, which is
        what a single destination has always meant.

        A workflow without steps adopts the file's steps, so the file's
        settings survive the merge. A workflow that already has steps
        keeps them and gains the imported targets: mapping to an
        existing workflow means using its operations.
        """
        doc = self._editor.doc
        workflow = next(
            (
                wf
                for wf in doc.workflows
                if target_workflow_uid and wf.uid == target_workflow_uid
            ),
            doc.workflows[0] if doc.workflows else None,
        )
        targets = self._imported_targets(items, source_layers)
        if workflow is None:
            workflow = default_workflow(_("Workflow 1"))
            workflow.setup_uid = target_setup.uid
            plan.pairs.append((doc, workflow))
        if workflow.steps:
            self._plan_assign(plan, list(workflow.steps), targets)
            return workflow
        built_steps = [
            step for built in built_workflows for step in built.steps
        ]
        if built_steps:
            new_steps = built_steps
        else:
            info = next(
                (each for each in (source_layers or []) if each.settings),
                None,
            )
            new_steps = self._build_steps_for(info, targets)
            self._plan_assign(plan, new_steps, targets)
        plan.steps.extend((workflow, step) for step in new_steps)
        return workflow

    def _flatten(
        self,
        plan: _CommitPlan,
        target_setup: Setup,
        items: list[DocItem],
    ) -> Workflow:
        """Assigns every imported item to the first workflow.

        This is the import that brings no steps of its own: a traced
        bitmap or a file without layers. The destination's steps gain
        the imported targets, or receive one default step when the
        workflow has none.
        """
        doc = self._editor.doc
        workflow = doc.workflows[0] if doc.workflows else None
        imported_targets = self._iter_targets(items)
        if workflow is None:
            workflow = default_workflow(_("Workflow 1"))
            workflow.setup_uid = target_setup.uid
            plan.pairs.append((doc, workflow))
        new_steps: list[Step] = []
        if not workflow.steps:
            new_steps = self._build_steps_for(None, imported_targets)
            plan.steps.extend((workflow, step) for step in new_steps)
        self._plan_assign(
            plan, [*workflow.steps, *new_steps], imported_targets
        )
        return workflow

    def _commit_items(
        self,
        items: list[DocItem],
        workflows: list[Workflow],
        mode: LayerImportMode,
        cmd_name: str,
        source_layers: list[SourceLayerInfo] | None = None,
        target_workflow_uid: str | None = None,
    ) -> list[Workflow]:
        """
        Adds the imported items to the document model using the history
        manager.

        The pipeline built any workflow the import contributes; this
        decides where it goes and, when it built none, which existing
        workflow the items join. The whole plan is one undo step.

        Returns the workflows that received items.
        """
        plan = self._resolve_destinations(
            items,
            workflows,
            mode,
            source_layers,
            target_workflow_uid,
        )

        with self._editor.history_manager.transaction(cmd_name) as t:
            for owner, item in plan.pairs:
                t.execute(
                    ListItemCommand(
                        owner_obj=owner,
                        item=item,
                        undo_command="remove_child",
                        redo_command="add_child",
                    )
                )
            for old, new in plan.replacements:
                t.execute(ReplaceWorkflowCommand(old=old, new=new))
            for workflow, step in plan.steps:
                t.execute(
                    ListItemCommand(
                        owner_obj=workflow,
                        item=step,
                        undo_command="remove_child",
                        redo_command="add_child",
                    )
                )
            for step, targets in plan.targets:
                t.execute(
                    ChangePropertyCommand(
                        target=step,
                        property_name="targets",
                        new_value=targets,
                        setter_method_name="set_targets",
                    )
                )

        return plan.workflows

    def _commit_items_to_document(
        self,
        items: list[DocItem],
        source: SourceAsset | None,
        filename: Path,
        assets: list["IAsset"] | None = None,
        spec: ImportSpec | None = None,
        source_layers: list[SourceLayerInfo] | None = None,
        workflows: list[Workflow] | None = None,
    ) -> list[Workflow]:
        """
        Adds the imported items and their source to the document model
        using the history manager.

        Returns the workflows that received items.
        """
        if source:
            self._editor.doc.add_asset(source)

        if assets:
            for asset in assets:
                self._editor.doc.add_asset(asset)

        cmd_name = _("Import {filename}").format(filename=filename.name)
        mode = self._layer_import_mode(spec)
        return self._commit_items(
            items,
            workflows or [],
            mode,
            cmd_name,
            source_layers,
            self._target_workflow_uid(spec),
        )

    def _finalize_import_on_main_thread(
        self,
        payload: ImportPayload,
        filename: Path,
        position_mm: Point | None,
        spec: ImportSpec | None = None,
    ):
        """
        Performs the final steps of an import on the main thread.
        This includes positioning items (which may send UI notifications) and
        committing them to the document (which fires signals that update UI).
        """
        item_info = (
            f"{len(payload.items)} items"
            if payload and payload.items
            else "0 items"
        )
        logger.debug(f"Item_info: {item_info} position_mm: {position_mm}")
        # 1. Position the new items. This is now safe as it runs on the main
        #    thread, so any notifications it sends are valid.
        self._position_newly_imported_items(payload.items, position_mm)

        # 2. Add the positioned items to the document model. This is also
        #    safe now as all subsequent signal handling will be on the
        #    main thread.
        dest_workflows = self._commit_items_to_document(
            payload.items,
            payload.source,
            filename,
            payload.assets,
            spec,
            payload.source_layers,
            payload.workflows,
        )

        # 3. Add default steps to the destination workflows.
        if dest_workflows:
            self._editor.step.add_default_steps_for_workflows(dest_workflows)

        # 4. Color the new steps against the whole document. An import
        #    builds one workflow per source layer, so coloring within a
        #    workflow would give every layer's first step the same color.
        self._editor.doc.color_uncolored_steps(replace_duplicates=True)

    def load_file_from_path(
        self,
        filename: Path,
        mime_type: str | None,
        spec: ImportSpec | None,
        position_mm: Point | None = None,
    ):
        """
        Public, synchronous method to launch a file import in the background.
        This is the clean entry point for the UI.

        Args:
            filename: Path to the file to import
            mime_type: MIME type of the file
            spec: What the import is asked for, or None to let the
                importer use its default vectorization.
            position_mm: Optional (x, y) tuple in world coordinates (mm)
                to center the imported item.
                        If None, items are centered on the workspace.
        """
        logger.debug(
            f"Loading file: {filename} spec: {spec} position_mm: {position_mm}"
        )

        # This wrapper adapts our clean async method to the TaskManager,
        # which expects a coroutine that accepts a 'ctx' argument.
        async def wrapper(ctx, fn, mt, import_spec, pos_mm):
            try:
                # Update task message for UI feedback
                ctx.set_message(
                    _("Importing {filename}...").format(filename=filename.name)
                )

                # 1. Run blocking I/O and CPU work in a background thread.
                mt = self.resolve_import_mime_type(fn, mt)
                import_result = await self._load_file_async(
                    fn, mt, import_spec
                )

                # 2. Validate the result.
                if not import_result or not import_result.payload:
                    errors = import_result.errors if import_result else []
                    if errors:
                        msg = "\n".join(dict.fromkeys(errors))
                    elif mt and mt.startswith("image/"):
                        msg = _(
                            "Failed to import {filename}. The image file "
                            "may be corrupted or in an unsupported format."
                        ).format(filename=fn.name)
                    else:
                        msg = _(
                            "Import failed: No items were created "
                            "from {filename}"
                        ).format(filename=fn.name)
                    logger.warning(
                        f"Importer created no items for '{fn.name}' "
                        f"(MIME: {mt})"
                    )
                    # Schedule the error notification on the main thread.
                    self._task_manager.schedule_on_main_thread(
                        self._editor.notification_requested.send,
                        self,
                        message=msg,
                    )
                    ctx.set_message(_("Import failed."))
                    return

                # 3. Schedule finalization on main thread and wait for it to
                #    signal completion back to this (background) thread.
                loop = asyncio.get_running_loop()
                main_thread_done = loop.create_future()

                def finalizer_and_callback():
                    """Wraps finalizer to signal future on completion/error."""
                    try:
                        assert import_result.payload, "Missing import payload"
                        self._finalize_import_on_main_thread(
                            import_result.payload, fn, pos_mm, import_spec
                        )
                        if not main_thread_done.done():
                            loop.call_soon_threadsafe(
                                main_thread_done.set_result, True
                            )
                    except Exception as e:
                        logger.exception(
                            "Failed import finalization on main thread."
                        )
                        if not main_thread_done.done():
                            loop.call_soon_threadsafe(
                                main_thread_done.set_exception, e
                            )

                self._task_manager.schedule_on_main_thread(
                    finalizer_and_callback
                )

                # Wait here until the main thread signals completion or error.
                await main_thread_done

                warnings = list(dict.fromkeys(import_result.warnings))
                if warnings:
                    self._task_manager.schedule_on_main_thread(
                        self._editor.notification_requested.send,
                        self,
                        message="\n".join(warnings),
                    )

                ctx.set_message(_("Import complete!"))
            except Exception as e:
                # This will catch failures from the importer or the finalizer.
                ctx.set_message(_("Import failed."))
                logger.error(
                    f"Import task for {fn.name} failed in wrapper.",
                    exc_info=e,
                )
                # Re-raise to ensure the task manager marks the task as failed.
                raise

        self._task_manager.add_coroutine(
            wrapper,
            filename,
            mime_type,
            spec,
            position_mm,
            key=f"import-{filename}",
        )

    def execute_batch_import(
        self,
        files: list[Path],
        spec: ImportSpec,
        pos: Point | None,
    ):
        """
        Imports multiple files using the same import settings.
        This spawns individual import tasks for each file.
        """
        for file_path in files:
            # We assume files are valid if passed here, or guess mime type
            # individually
            mime_type, _ = mimetypes.guess_type(file_path)
            self.load_file_from_path(file_path, mime_type, spec, pos)

    def _calculate_items_bbox(
        self,
        items: list[DocItem],
    ) -> Rect | None:
        """
        Calculates the world-space bounding box that encloses a list of
        DocItems by taking the union of their individual bboxes.
        This is more robust than item.bbox for un-parented items.
        """
        if not items:
            return None

        all_rects = []
        for item in items:
            FileCmd._collect_item_rects(item, Matrix.identity(), all_rects)

        if not all_rects:
            return None

        # Calculate the union of all collected rectangles
        min_x, min_y, w, h = all_rects[0]
        max_x = min_x + w
        max_y = min_y + h

        for x, y, w, h in all_rects[1:]:
            min_x = min(min_x, x)
            min_y = min(min_y, y)
            max_x = max(max_x, x + w)
            max_y = max(max_y, y + h)

        return min_x, min_y, max_x - min_x, max_y - min_y

    @staticmethod
    def _collect_item_rects(
        item: DocItem,
        parent_transform: Matrix,
        rects: list[Rect],
    ) -> None:
        """Appends the world rects of an item's visible content.

        Groups carry no geometry of their own, so their children are
        measured instead, each with the parent transforms applied.
        """
        # FIX: Use the item's matrix directly. This is robust for
        # items not yet in the document tree, as their matrix IS their
        # world transform at this point.
        item_transform = parent_transform @ item.matrix
        if isinstance(item, Group):
            for child in item.children:
                if isinstance(child, (Group, WorkPiece)):
                    FileCmd._collect_item_rects(child, item_transform, rects)
            return

        item_bbox_local = item.get_local_bbox()
        if not item_bbox_local:
            return

        # Transform the four corners of the local bounding box
        corners = [
            (item_bbox_local[0], item_bbox_local[1]),
            (
                item_bbox_local[0] + item_bbox_local[2],
                item_bbox_local[1],
            ),
            (
                item_bbox_local[0] + item_bbox_local[2],
                item_bbox_local[1] + item_bbox_local[3],
            ),
            (
                item_bbox_local[0],
                item_bbox_local[1] + item_bbox_local[3],
            ),
        ]
        world_corners = [item_transform.transform_point(p) for p in corners]

        min_x = min(p[0] for p in world_corners)
        min_y = min(p[1] for p in world_corners)
        max_x = max(p[0] for p in world_corners)
        max_y = max(p[1] for p in world_corners)
        rects.append((min_x, min_y, max_x - min_x, max_y - min_y))

    def _scale_to_fit_if_oversized(self, items: list[DocItem]) -> float:
        """
        Scales items to fit within machine work area if they are too
        large, preserving aspect ratio.

        Returns the scale factor applied (1.0 if no scaling was needed).
        """
        config = get_context().config
        if not config or not config.machine:
            logger.warning(
                "Cannot fit/position imported items: "
                "machine dimensions unknown."
            )
            return 1.0

        # The imported items are WorkPieces; measure them directly.
        content_items = list(items)
        if not content_items:
            logger.warning("No positionable content found to fit/position.")
            return 1.0

        # Calculate the bounding box of the actual content.
        bbox = self._calculate_items_bbox(content_items)
        if not bbox:
            logger.warning(
                "Cannot fit/position imported items: no bounding box."
            )
            return 1.0

        bbox_x, bbox_y, bbox_w, bbox_h = bbox
        area_x, area_y, area_w, area_h = config.machine.work_area
        logger.debug(
            f"_fit_and_position_at_reference_origin: bbox=({bbox_x:.2f}, "
            f"{bbox_y:.2f}, {bbox_w:.2f}, {bbox_h:.2f}), "
            f"work_area="
            f"({area_x:.2f}, {area_y:.2f}, {area_w:.2f}, {area_h:.2f})"
        )

        # Scale to fit if necessary, preserving aspect ratio
        scale_factor = 1.0
        if bbox_w > area_w or bbox_h > area_h:
            scale_w = area_w / bbox_w if bbox_w > 1e-9 else 1.0
            scale_h = area_h / bbox_h if bbox_h > 1e-9 else 1.0
            scale_factor = min(scale_w, scale_h)

        if scale_factor < 1.0:
            # The pivot for scaling should be the center of the bounding box
            bbox_center_x = bbox_x + bbox_w / 2
            bbox_center_y = bbox_y + bbox_h / 2

            # The transformation is: T(pivot) @ S(scale) @ T(-pivot)
            t_to_origin = Matrix.translation(-bbox_center_x, -bbox_center_y)
            s = Matrix.scale(scale_factor, scale_factor)
            t_back = Matrix.translation(bbox_center_x, bbox_center_y)
            transform_matrix = t_back @ s @ t_to_origin

            # Apply the group transform to each piece of content.
            for item in content_items:
                item.matrix = transform_matrix @ item.matrix

        return scale_factor

    def _position_at_reference_origin(self, items: list[DocItem]):
        """
        Positions items at the reference origin.

        The caller is responsible for calling _scale_to_fit_if_oversized()
        before this method.
        """
        config = get_context().config
        if not config or not config.machine:
            logger.warning(
                "Cannot fit/position imported items: "
                "machine dimensions unknown."
            )
            return

        content_items = list(items)
        if not content_items:
            return

        bbox = self._calculate_items_bbox(content_items)
        if not bbox:
            return  # Should not happen, but for safety
        bbox_x, bbox_y, bbox_w, bbox_h = bbox

        machine = config.machine
        # Position at reference origin
        # The reference origin is where the user expects (0,0) to be.
        # The panel gives us the reference origin in world coords; we use
        # world_position_from_origin to handle origin corner adjustment.
        ref_x, ref_y = machine.panel.reference_position_world
        target_x, target_y = machine.panel.world_position_from_origin(
            ref_x, ref_y, (bbox_w, bbox_h)
        )

        # Calculate translation to move bbox top-left to the target position
        delta_x = target_x - bbox_x
        delta_y = target_y - bbox_y

        # Apply the same translation to all top-level imported items
        if abs(delta_x) > 1e-9 or abs(delta_y) > 1e-9:
            translation_matrix = Matrix.translation(delta_x, delta_y)
            # Apply the group transform to each piece of content.
            for item in content_items:
                item.matrix = translation_matrix @ item.matrix

    def _show_scale_down_notification(
        self, content_items: list[DocItem], scale_factor: float
    ):
        """
        Shows a persistent notification that the imported item was scaled
        down, with an undo action that reverts the scaling.
        """
        # Notification with Undo logic
        # We define this after centering so the callback can handle the
        # final position correctly.

        def _undo_scaling_callback():
            """
            Reverts the auto-scaling applied during import.
            It scales the items back up around their CURRENT center.
            """
            # Use the content items for calculation and transformation
            current_bbox = self._calculate_items_bbox(content_items)
            if not current_bbox:
                return

            cur_x, cur_y, cur_w, cur_h = current_bbox
            cur_cx = cur_x + cur_w / 2
            cur_cy = cur_y + cur_h / 2

            inv_scale = 1.0 / scale_factor

            # Create a matrix that scales by 1/factor around the current
            # center
            undo_matrix = Matrix.scale(
                inv_scale, inv_scale, center=(cur_cx, cur_cy)
            )

            changes = []
            for item in content_items:
                current = item.matrix
                new_m = undo_matrix @ current
                changes.append((item, current, new_m))

            self._editor.transform.create_transform_transaction(changes)

        msg = _(
            "⚠️ Imported item was larger than the work area and has been "
            "scaled down to fit."
        )
        logger.info(msg)
        self._editor.notification_requested.send(
            self,
            message=msg,
            persistent=True,
            action_label=_("Reset"),
            action_callback=_undo_scaling_callback,
        )

    def assemble_job_in_background(
        self,
        when_done: Callable[
            [BaseArtifactHandle | None, Exception | None], None
        ],
    ):
        """
        Asynchronously runs the full job assembly in a background process.
        This method is non-blocking and returns immediately.

        Args:
            when_done: A callback executed upon completion. It receives
                       an ArtifactHandle on success, or (None, error) on
                       failure.
        """
        self._editor.pipeline.generate_job_artifact(when_done=when_done)

    def export_gcode_to_path(self, file_path: Path):
        """
        Asynchronously generates and exports G-code to a specific path.
        This is a non-blocking, fire-and-forget method for the UI.
        """
        artifact_store = self._editor.pipeline.artifact_store

        def _on_export_assembly_done(
            handle: BaseArtifactHandle | None,
            error: Exception | None,
        ):
            try:
                if error:
                    raise error

                with artifact_store.checkout_handle(handle) as artifact:
                    if not artifact:
                        raise ValueError(
                            "Assembly process returned no artifact."
                        )
                    if not isinstance(artifact, JobArtifact):
                        raise TypeError("Expected a JobArtifact for export.")
                    if artifact.machine_code is None:
                        raise ValueError(
                            "Final artifact is missing G-code data."
                        )

                    file_path.write_text(
                        artifact.machine_code, encoding="utf-8"
                    )

                    logger.info(f"Successfully exported G-code to {file_path}")
                    msg = _("Export successful: {name}").format(
                        name=file_path.name
                    )
                    self._editor.notification_requested.send(self, message=msg)
                    self._task_manager.schedule_on_main_thread(
                        self.gcode_exported.send, self
                    )

            except Exception as e:
                logger.error(
                    f"G-code export to {file_path} failed.", exc_info=e
                )
                self._editor.notification_requested.send(
                    self, message=_("Export failed: {error}").format(error=e)
                )

        self.assemble_job_in_background(when_done=_on_export_assembly_done)

    def export_object_to_path(self, file_path: Path, workpiece: WorkPiece):
        """
        Exports a workpiece to a file.

        Supports multiple formats based on file extension:
        - .rfs: Rayforge Sketch (parametric, sketch-based only)
        - .svg: SVG format
        - .dxf: DXF format
        - .cdr: CorelDRAW format

        This is a synchronous method for the UI.
        """
        ext = file_path.suffix.lower()
        if ext == ".rfs":
            return self._export_sketch_to_rfs(file_path, workpiece)

        geo = workpiece.get_world_geometry()
        if geo is None or geo.is_empty():
            raise ValueError(
                "Cannot export: The selected item has no geometry."
            )

        if ext == ".svg":
            exporter = GeometrySvgExporter(geo)
        elif ext == ".dxf":
            exporter = GeometryDxfExporter(geo)
        elif ext == ".cdr":
            exporter = CorelDrawExporter(geo)
        else:
            raise ValueError(f"Unsupported export format: {ext}")

        return self._do_export(file_path, exporter)

    def _export_sketch_to_rfs(
        self, file_path: Path, workpiece: WorkPiece
    ) -> bool:
        """Export a sketch-based workpiece to RFS format."""
        exporter_cls = exporter_registry.get_by_extension(file_path.suffix)
        if not exporter_cls:
            raise ValueError(
                f"No exporter registered for extension {file_path.suffix}"
            )
        exporter = cast(type[Exporter], exporter_cls)(workpiece)
        return self._do_export(file_path, exporter)

    def _do_export(self, file_path: Path, exporter) -> bool:
        """Execute the export and handle notifications."""
        try:
            data = exporter.export()
            file_path.write_bytes(data)
            logger.info(f"Successfully exported object to {file_path}")
            msg = _("Object exported successfully.")
            self._editor.notification_requested.send(self, message=msg)
            return True
        except Exception as e:
            logger.error(f"Failed to export object to {file_path}", exc_info=e)
            self._editor.notification_requested.send(
                self,
                message=_("Failed to export object: {error}").format(
                    error=str(e)
                ),
            )
            return False

    def export_document_to_path(self, file_path: Path) -> bool:
        """
        Exports all workpieces in the document to a file.

        Supports multiple formats based on file extension:
        - .svg: SVG format
        - .dxf: DXF format
        - .cdr: CorelDRAW format

        This is a synchronous method for the UI.
        """
        geometries = []
        for wp in self._editor.doc.get_descendants(WorkPiece):
            geo = wp.get_world_geometry()
            if geo is not None and not geo.is_empty():
                geometries.append(geo)

        if not geometries:
            self._editor.notification_requested.send(
                self,
                message=_("Cannot export: Document has no geometry."),
            )
            return False

        ext = file_path.suffix.lower()
        if ext == ".svg":
            exporter = MultiGeometrySvgExporter(geometries)
        elif ext == ".dxf":
            exporter = MultiGeometryDxfExporter(geometries)
        elif ext == ".cdr":
            exporter = MultiGeometryCorelDrawExporter(geometries)
        else:
            raise ValueError(f"Unsupported export format: {ext}")

        try:
            data = exporter.export()
            file_path.write_bytes(data)
            logger.info(f"Successfully exported document to {file_path}")
            msg = _("Document exported successfully.")
            self._editor.notification_requested.send(self, message=msg)
            return True
        except Exception as e:
            logger.error(
                f"Failed to export document to {file_path}", exc_info=e
            )
            self._editor.notification_requested.send(
                self,
                message=_("Failed to export document: {error}").format(
                    error=str(e)
                ),
            )
            return False

    def save_project_to_path(self, file_path: Path):
        """
        Saves the current document to a .ryp project file.
        This is a synchronous method for the UI.
        """
        try:
            doc_dict = self._editor.doc.to_dict()
            json_bytes = json.dumps(doc_dict, indent=2).encode("utf-8")
            with zipfile.ZipFile(
                file_path, "w", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                zf.writestr("project.json", json_bytes)
            self._editor.set_file_path(file_path)
            self._editor.mark_as_saved()
            logger.info(f"Successfully saved project to {file_path}")
            msg = _("Project saved: {name}").format(name=file_path.name)
            self._editor.notification_requested.send(self, message=msg)
            return True
        except Exception as e:
            logger.error(f"Failed to save project to {file_path}", exc_info=e)
            self._editor.notification_requested.send(
                self, message=_("Save failed: {error}").format(error=str(e))
            )
            return False

    @staticmethod
    def _read_project_content(file_path: Path) -> str:
        if zipfile.is_zipfile(file_path):
            with zipfile.ZipFile(file_path, "r") as zf:
                return zf.read("project.json").decode("utf-8")
        return file_path.read_text(encoding="utf-8")

    def load_project_from_path(self, file_path: Path):
        """
        Loads a .ryp project file and replaces the current document.
        This is a synchronous method for the UI.
        """
        try:
            if not file_path.exists():
                msg = _("File not found: {name}").format(name=file_path.name)
                self._editor.notification_requested.send(self, message=msg)
                return False

            file_content = self._read_project_content(file_path)
            doc_dict = json.loads(file_content)

            from ..core.asset import UnknownAsset
            from ..core.doc import Doc

            new_doc = Doc.from_dict(doc_dict)

            self._editor.set_doc(new_doc)
            self._editor.set_file_path(file_path)
            self._editor.mark_as_saved()
            self._editor.doc.updated.send(self._editor.doc)

            if new_doc.newer_schema_version is not None:
                self._editor.notification_requested.send(
                    self,
                    message=_(
                        "This project uses document schema {version}, which "
                        "is newer than this version of Rayforge supports "
                        "({supported}). Some data may not load or save "
                        "correctly."
                    ).format(
                        version=new_doc.newer_schema_version,
                        supported=CURRENT_DOC_SCHEMA_VERSION,
                    ),
                    persistent=True,
                )

            labels = _unsupported_coolant_labels(
                new_doc, self._editor.context.machine
            )
            if labels:
                self._editor.notification_requested.send(
                    self,
                    message=_(
                        "This project uses cooling methods not supported by "
                        "the current machine: {methods}"
                    ).format(methods=", ".join(labels)),
                    persistent=True,
                )

            unknown_assets = [
                asset
                for asset in new_doc.get_all_assets()
                if isinstance(asset, UnknownAsset)
            ]
            if unknown_assets:
                self._editor.notification_requested.send(
                    self,
                    message=_(
                        "{count} asset(s) require disabled addon(s)"
                    ).format(count=len(unknown_assets)),
                    persistent=True,
                )

            logger.info(f"Successfully loaded project from {file_path}")
            return True
        except json.JSONDecodeError as e:
            logger.error(
                f"Failed to parse project file {file_path}: {e}",
                exc_info=e,
            )
            self._editor.notification_requested.send(
                self, message=_("Invalid project file format")
            )
            return False
        except Exception as e:
            logger.error(
                f"Failed to load project from {file_path}", exc_info=e
            )
            self._editor.notification_requested.send(
                self, message=_("Load failed: {error}").format(error=str(e))
            )
            return False

    def reimport_from_source_asset(
        self,
        source_asset: SourceAsset,
        spec: ImportSpec,
        position_mm: Point | None = None,
    ) -> ImportResult | None:
        """
        Re-run the import pipeline for an existing SourceAsset, producing
        fresh (or additional) workpieces from the original data.

        Unlike the normal import path, no new SourceAsset is added to the
        document -- the existing one is reused.
        """
        meta = source_asset.metadata
        importer_cls_name = meta.get("_importer_class")
        if not importer_cls_name:
            logger.warning(
                "Cannot reimport: SourceAsset has no _importer_class metadata"
            )
            return None
        importer_cls = importer_registry.get_by_name(importer_cls_name)
        if not importer_cls:
            logger.warning(
                f"Cannot reimport: importer '{importer_cls_name}' not "
                f"registered"
            )
            return None

        importer = importer_cls(
            data=source_asset.original_data,
            source_file=source_asset.source_file or Path("Untitled"),
        )
        import_result = importer.get_doc_items_for_reimport(source_asset, spec)

        if not import_result or not import_result.payload:
            return import_result

        self._finalize_reimport(
            import_result.payload,
            position_mm,
            spec,
        )
        return import_result

    def _finalize_reimport(
        self,
        payload: ImportPayload,
        position_mm: Point | None,
        spec: ImportSpec | None = None,
    ):
        """
        Commit reimported items to the document.

        Unlike _finalize_import_on_main_thread, this does NOT add a new
        SourceAsset -- the existing one is reused. A re-import replaces
        the parts in place, so it never adds a workflow of its own even
        when the spec asks for one.
        """
        self._position_newly_imported_items(payload.items, position_mm)

        mode = self._layer_import_mode(spec)
        dest_workflows = self._commit_items(
            payload.items,
            [],
            mode,
            _("Re-Import"),
            payload.source_layers,
            self._target_workflow_uid(spec),
        )
        if dest_workflows:
            self._editor.step.add_default_steps_for_workflows(dest_workflows)
