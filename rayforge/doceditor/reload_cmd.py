from __future__ import annotations

import json
import logging
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field, replace
from gettext import gettext as _
from gettext import ngettext
from pathlib import Path
from typing import TYPE_CHECKING, Any

from raygeo.geo import Geometry, Matrix

from ..core.color_preset import get_color_preset_mgr
from ..core.group import Group
from ..core.import_spec import ImportSpec, LayerImportMode
from ..core.item import DocItem
from ..core.source_asset import SourceAsset
from ..core.source_asset_segment import SourceAssetSegment
from ..core.step import Step
from ..core.step_target import StepTarget
from ..core.tab import Tab
from ..core.undo import Command, ListItemCommand
from ..core.vectorization_spec import LayerSource, PassthroughSpec
from ..core.workflow import Workflow, default_workflow
from ..core.workpiece import WorkPiece
from ..image import importer_registry
from ..image.assembler import ItemAssembler
from ..image.base_importer import Importer
from ..image.structures import (
    ImportResult,
    ParsingResult,
    SourceLayerInfo,
)

if TYPE_CHECKING:
    from .editor import DocEditor

logger = logging.getLogger(__name__)


def _physical_target(item: WorkPiece | Group) -> WorkPiece | Group:
    """The outermost group around an item, or the item itself."""
    while isinstance(item.parent, Group):
        item = item.parent
    return item


TAB_TOLERANCE_MM = 1.0
MAX_LISTED_TABS = 5

_SOURCE_DATA_FIELDS = (
    "original_data",
    "base_render_data",
    "thumbnail_data",
    "renderer",
    "metadata",
    "width_px",
    "height_px",
    "width_mm",
    "height_mm",
)


@dataclass
class DroppedTab:
    """A tab that no longer fits the reloaded outline."""

    workpiece_name: str
    x_mm: float
    y_mm: float
    distance_mm: float

    def describe(self) -> str:
        return _("{name} ({x:.1f}, {y:.1f} mm)").format(
            name=self.workpiece_name, x=self.x_mm, y=self.y_mm
        )


@dataclass
class ReloadReport:
    """Summary of what a reload changed in the document."""

    source_name: str
    updated: int = 0
    added: int = 0
    removed: int = 0
    skipped: int = 0
    dropped_tabs: list[DroppedTab] = field(default_factory=list)
    error: str | None = None

    @property
    def tabs_dropped(self) -> int:
        return len(self.dropped_tabs)

    def describe(self) -> str:
        if self.error:
            return _("Could not reload {name}: {error}").format(
                name=self.source_name, error=self.error
            )
        parts = [
            _("Reloaded {name}").format(name=self.source_name),
        ]
        if self.added:
            parts.append(
                ngettext(
                    "{n} new element added",
                    "{n} new elements added",
                    self.added,
                ).format(n=self.added)
            )
        if self.removed:
            parts.append(
                ngettext(
                    "{n} element no longer in the file was removed",
                    "{n} elements no longer in the file were removed",
                    self.removed,
                ).format(n=self.removed)
            )
        if self.skipped:
            parts.append(
                ngettext(
                    "{n} edited element was left unchanged",
                    "{n} edited elements were left unchanged",
                    self.skipped,
                ).format(n=self.skipped)
            )
        if self.dropped_tabs:
            parts.append(self._describe_dropped_tabs())
        return "; ".join(parts)

    def _describe_dropped_tabs(self) -> str:
        count = len(self.dropped_tabs)
        places = ", ".join(
            tab.describe() for tab in self.dropped_tabs[:MAX_LISTED_TABS]
        )
        if count > MAX_LISTED_TABS:
            places += " " + _("and {n} more").format(n=count - MAX_LISTED_TABS)
        return ngettext(
            "{n} tab more than {limit:.1f} mm from the new outline was "
            "removed: {places}",
            "{n} tabs more than {limit:.1f} mm from the new outline were "
            "removed: {places}",
            count,
        ).format(n=count, limit=TAB_TOLERANCE_MM, places=places)


class ReplaceSourceDataCommand(Command):
    """Swaps the imported data of a SourceAsset, keeping its identity."""

    def __init__(
        self,
        asset: SourceAsset,
        new_values: dict[str, Any],
        name: str | None = None,
    ):
        super().__init__(name)
        self.asset = asset
        self.new_values = new_values
        self.old_values = {key: getattr(asset, key) for key in new_values}

    def _apply(self, values: dict[str, Any]) -> None:
        for key, value in values.items():
            setattr(self.asset, key, value)
        self.asset.clear_base_image_cache()
        self.asset.updated.send(self.asset)

    def execute(self) -> None:
        self._apply(self.new_values)

    def undo(self) -> None:
        self._apply(self.old_values)


@dataclass
class _WorkPieceState:
    segment: SourceAssetSegment | None
    matrix: Matrix
    natural_size: tuple[float, float]
    tabs: list[Tab]


class ReloadWorkPieceCommand(Command):
    """Replaces the source-derived state of a WorkPiece."""

    def __init__(
        self,
        workpiece: WorkPiece,
        new_state: _WorkPieceState,
        name: str | None = None,
    ):
        super().__init__(name)
        self.workpiece = workpiece
        self.new_state = new_state
        self.old_state = _WorkPieceState(
            segment=workpiece.source_segment,
            matrix=workpiece.matrix.copy(),
            natural_size=workpiece.natural_size,
            tabs=list(workpiece.tabs),
        )

    def _apply(self, state: _WorkPieceState) -> None:
        wp = self.workpiece
        wp.natural_width_mm, wp.natural_height_mm = state.natural_size
        wp.tabs = list(state.tabs)
        wp.matrix = state.matrix
        segment_changed = wp.source_segment != state.segment
        wp.source_segment = state.segment
        if not segment_changed:
            wp.clear_render_cache()
            wp.updated.send(wp)

    def execute(self) -> None:
        self._apply(self.new_state)

    def undo(self) -> None:
        self._apply(self.old_state)


@dataclass
class _Fresh:
    """A workpiece produced by running the import pipeline once."""

    workpiece: WorkPiece
    source_layer: SourceLayerInfo | None = None
    group_key: tuple[str, ...] = ()

    @property
    def key(self) -> tuple[str | None, tuple[str, ...]]:
        """What identifies the part in its file: its layer and groups.

        A part's layer alone no longer names it: several parts can sit
        on one layer, told apart by the groups they are in.
        """
        segment = self.workpiece.source_segment
        layer_id = segment.layer_id if segment else None
        return (layer_id, self.group_key)


def _group_key(parent: DocItem | None) -> tuple[str, ...]:
    """The imported groups a part sits in, outermost first."""
    key: list[str] = []
    while isinstance(parent, Group):
        if parent.import_group_id:
            key.append(parent.import_group_id)
        parent = parent.parent
    key.reverse()
    return tuple(key)


@dataclass
class _Plan:
    source_values: dict[str, Any] | None = None
    updates: list[tuple[WorkPiece, _WorkPieceState]] = field(
        default_factory=list
    )
    removals: list[WorkPiece] = field(default_factory=list)
    additions: list[tuple[DocItem, DocItem]] = field(default_factory=list)
    new_layers: list[tuple[SourceLayerInfo, WorkPiece, WorkPiece, str]] = (
        field(default_factory=list)
    )


def _spec_key(spec: ImportSpec) -> str:
    return json.dumps(spec.to_dict(), sort_keys=True, default=str)


def _source_of(result: ImportResult) -> SourceAsset:
    assert result.payload is not None and result.payload.source is not None
    return result.payload.source


def _fresh_items(
    result: ImportResult,
) -> dict[tuple[str | None, tuple], _Fresh]:
    """The imported parts, addressed by the groups and layer they sit in.

    A file that reports no groups of its own keeps using the layer, so
    an import without structure reloads as it always did.
    """
    items: dict[tuple[str | None, tuple], _Fresh] = {}
    if not result.payload:
        return items
    layers_by_id = {
        info.layer_id: info for info in result.payload.source_layers
    }
    for item in _iter_workpieces(result.payload.items):
        if not item.source_segment:
            continue
        layer_id = item.source_segment.layer_id
        key = (layer_id, _group_key(item.parent))
        items[key] = _Fresh(item, layers_by_id.get(layer_id), key[1])
    return items


def _iter_workpieces(items: list[DocItem]) -> list[WorkPiece]:
    """Every part in the given items, whatever groups it sits in."""
    parts: list[WorkPiece] = []
    for item in items:
        if isinstance(item, WorkPiece):
            parts.append(item)
        elif isinstance(item, Group):
            parts.extend(_iter_workpieces(item.children))
    return parts


def _page_bottom_mm(parse_result: ParsingResult) -> float:
    ref = (
        parse_result.untrimmed_document_bounds or parse_result.document_bounds
    )
    return (ref[1] + ref[3]) * parse_result.native_unit_to_mm


def _anchor_shift(old: ImportResult, new: ImportResult) -> Matrix:
    """
    Fresh imports of Y-down formats measure positions from the bottom of
    the page. This shift re-anchors the new import to the top of the old
    page, so content keeps its place when the page height changes.
    """
    old_parse, new_parse = old.parse_result, new.parse_result
    if not old_parse or not new_parse:
        return Matrix.identity()
    if not (old_parse.is_y_down and new_parse.is_y_down):
        return Matrix.identity()
    shift = _page_bottom_mm(old_parse) - _page_bottom_mm(new_parse)
    return Matrix.translation(0.0, shift)


def _dropped_tab(
    wp: WorkPiece,
    boundaries: Geometry,
    tab: Tab,
    world: Matrix,
    distance: float,
) -> DroppedTab:
    point = boundaries.get_point_at(tab.segment_index, tab.pos)
    local = (point[0], point[1]) if point is not None else (0.0, 0.0)
    x, y = world.transform_point(local)
    return DroppedTab(wp.name, x, y, distance)


def _local_geometry(boundaries: Geometry, matrix: Matrix) -> Geometry:
    geo = boundaries.copy()
    geo.transform(matrix)
    return geo


class ReloadCmd:
    """Reloads imported sources from their files on disk."""

    def __init__(self, editor: DocEditor):
        self._editor = editor

    def workpieces_for(self, asset: SourceAsset) -> list[WorkPiece]:
        return [
            wp
            for wp in self._editor.doc.all_workpieces
            if wp.source_segment
            and wp.source_segment.source_asset_uid == asset.uid
        ]

    def sources_of(self, items: list[DocItem]) -> list[SourceAsset]:
        """Returns the distinct sources the given workpieces came from."""
        sources: list[SourceAsset] = []
        for item in items:
            if not isinstance(item, WorkPiece) or not item.source_segment:
                continue
            asset = self._editor.doc.get_source_asset_by_uid(
                item.source_segment.source_asset_uid
            )
            if asset is not None and all(
                asset.uid != known.uid for known in sources
            ):
                sources.append(asset)
        return sources

    def can_relink(self, asset: SourceAsset) -> bool:
        return bool(asset.metadata.get("_importer_class"))

    def can_reload(self, asset: SourceAsset) -> bool:
        return self.can_relink(asset) and asset.source_file.is_file()

    def reload_source(
        self, asset: SourceAsset, data: bytes | None = None
    ) -> ReloadReport:
        """
        Replaces the data of a source with the given bytes (or the current
        file on disk) and updates every workpiece made from it in place,
        as a single undoable step.
        """
        return self._reload(asset, asset.source_file, data)

    def relink_source(self, asset: SourceAsset, path: Path) -> ReloadReport:
        """
        Points a source at another file and reloads it from there, as a
        single undoable step.
        """
        return self._reload(asset, path, None)

    def _reload(
        self, asset: SourceAsset, path: Path, data: bytes | None
    ) -> ReloadReport:
        report = ReloadReport(source_name=asset.name)
        try:
            if data is None:
                data = path.read_bytes()
            plan = self._plan(asset, path, data, report)
        except Exception as e:
            logger.exception(f"Reload of {path} failed")
            report.error = str(e)
            self._editor.notification_requested.send(
                self, message=report.describe()
            )
            return report

        self._apply(asset, plan)
        self._editor.notification_requested.send(
            self, message=report.describe()
        )
        return report

    def _importer_class(self, asset: SourceAsset) -> type[Importer]:
        name = asset.metadata.get("_importer_class")
        importer_cls = importer_registry.get_by_name(name) if name else None
        if importer_cls is None:
            raise ValueError(_("the file type is not known"))
        return importer_cls

    @staticmethod
    def _run(
        importer_cls: type[Importer],
        data: bytes,
        path: Path,
        spec: ImportSpec | None,
    ) -> ImportResult:
        """Runs the import for its parts, never for a workflow.

        A reload keeps the document's own workflows, so the spec's run
        order -- the only thing that would build one -- is left out.
        """
        if spec is not None:
            spec = replace(spec, run_order=None)
        result = importer_cls(data, path).get_doc_items(spec)
        if not result or not result.payload or not result.payload.source:
            errors = result.errors if result else []
            raise ValueError(
                "; ".join(errors) or _("the file could not be read")
            )
        return result

    @staticmethod
    def _layer_ids(
        importer_cls: type[Importer],
        data: bytes,
        path: Path,
        spec: ImportSpec,
    ) -> list[str]:
        manifest = importer_cls(data, path).scan()
        vectorization = spec.vectorization
        if (
            isinstance(vectorization, PassthroughSpec)
            and vectorization.layer_source is LayerSource.COLORS
        ):
            layers = manifest.color_layers
        else:
            layers = manifest.layers
        return [layer.id for layer in layers]

    def _spec_for_new_data(
        self,
        importer_cls: type[Importer],
        asset: SourceAsset,
        path: Path,
        data: bytes,
        spec: ImportSpec,
    ) -> ImportSpec:
        """
        If all layers of the old file were imported, the new file's layers
        are all imported too. A chosen subset stays as it is.
        """
        if not isinstance(spec.vectorization, PassthroughSpec):
            return spec
        if not spec.active_layer_ids:
            return spec
        old_ids = self._layer_ids(
            importer_cls, asset.original_data, path, spec
        )
        if not set(old_ids) <= set(spec.active_layer_ids):
            return spec
        new_ids = self._layer_ids(importer_cls, data, path, spec)
        return replace(spec, active_layer_ids=new_ids)

    def _plan(
        self,
        asset: SourceAsset,
        path: Path,
        data: bytes,
        report: ReloadReport,
    ) -> _Plan:
        importer_cls = self._importer_class(asset)
        plan = _Plan()
        groups: dict[str, list[WorkPiece]] = defaultdict(list)
        for wp in self.workpieces_for(asset):
            if wp.has_edited_boundaries:
                report.skipped += 1
            elif wp.source_segment:
                key = _spec_key(wp.source_segment.import_spec)
                groups[key].append(wp)

        new_source = None
        for workpieces in groups.values():
            result = self._plan_group(
                importer_cls, asset, path, data, workpieces, plan, report
            )
            new_source = new_source or _source_of(result)

        if new_source is None:
            result = self._run(importer_cls, data, path, None)
            new_source = _source_of(result)

        metadata = dict(new_source.metadata)
        for key in ("_importer_class", "_importer_mime"):
            if key in asset.metadata:
                metadata.setdefault(key, asset.metadata[key])
        plan.source_values = {
            key: getattr(new_source, key) for key in _SOURCE_DATA_FIELDS
        }
        plan.source_values["metadata"] = metadata
        if path != asset.source_file:
            plan.source_values["source_file"] = path
            if asset.name == asset.source_file.name:
                plan.source_values["name"] = path.name
        return plan

    def _plan_group(
        self,
        importer_cls: type[Importer],
        asset: SourceAsset,
        path: Path,
        data: bytes,
        workpieces: list[WorkPiece],
        plan: _Plan,
        report: ReloadReport,
    ) -> ImportResult:
        segment = workpieces[0].source_segment
        assert segment is not None
        spec = segment.import_spec
        new_spec = self._spec_for_new_data(
            importer_cls, asset, path, data, spec
        )
        old_result = self._run(importer_cls, asset.original_data, path, spec)
        new_result = self._run(importer_cls, data, path, new_spec)
        if not _fresh_items(new_result):
            raise ValueError(_("the file contains nothing to import"))

        old_items = _fresh_items(old_result)
        new_items = _fresh_items(new_result)
        anchor = _anchor_shift(old_result, new_result)

        reference: tuple[WorkPiece, Matrix] | None = None
        for wp in workpieces:
            assert wp.source_segment is not None
            layer_id = wp.source_segment.layer_id
            key = (layer_id, _group_key(wp.parent))
            old = old_items.get(key)
            if old is None:
                report.skipped += 1
                continue
            delta = wp.matrix @ old.workpiece.matrix.invert()
            new = new_items.get(key)
            if new is None:
                plan.removals.append(wp)
                report.removed += 1
                continue
            reference = reference or (wp, delta)
            state = self._new_state(
                wp, new.workpiece, delta @ anchor, asset, new_spec, report
            )
            plan.updates.append((wp, state))
            report.updated += 1

        if reference is not None:
            for key, new in new_items.items():
                if key in old_items:
                    continue
                self._plan_addition(
                    new, reference, anchor, asset, new_spec, plan
                )
                report.added += 1
        return new_result

    @staticmethod
    def _adopt_segment(
        fresh: WorkPiece,
        asset: SourceAsset,
        spec: ImportSpec,
        previous: SourceAssetSegment | None,
    ) -> SourceAssetSegment:
        assert fresh.source_segment is not None
        modifiers = previous.image_modifier_chain if previous else []
        return replace(
            fresh.source_segment,
            source_asset_uid=asset.uid,
            import_spec=spec,
            image_modifier_chain=deepcopy(modifiers),
        )

    def _new_state(
        self,
        wp: WorkPiece,
        fresh: WorkPiece,
        delta: Matrix,
        asset: SourceAsset,
        spec: ImportSpec,
        report: ReloadReport,
    ) -> _WorkPieceState:
        matrix = delta @ fresh.matrix
        segment = self._adopt_segment(fresh, asset, spec, wp.source_segment)
        tabs, dropped = self._remap_tabs(wp, fresh, matrix)
        for tab in dropped:
            logger.info(
                f"Reload dropped a tab of {tab.workpiece_name} at "
                f"({tab.x_mm:.2f}, {tab.y_mm:.2f}) mm, "
                f"{tab.distance_mm:.2f} mm from the new outline"
            )
        report.dropped_tabs.extend(dropped)
        return _WorkPieceState(
            segment=segment,
            matrix=matrix,
            natural_size=fresh.natural_size,
            tabs=tabs,
        )

    @staticmethod
    def _remap_tabs(
        wp: WorkPiece, fresh: WorkPiece, matrix: Matrix
    ) -> tuple[list[Tab], list[DroppedTab]]:
        """
        Moves each tab to the closest point of the new outline, measured
        in the workpiece's parent space. Tabs whose outline moved away are
        dropped and reported with their former world position.
        """
        if not wp.tabs:
            return [], []
        old_boundaries = wp.boundaries
        new_boundaries = fresh.boundaries
        world = wp.get_world_transform()
        if old_boundaries is None or new_boundaries is None:
            x, y = world.transform_point((0.0, 0.0))
            return [], [
                DroppedTab(wp.name, x, y, float("inf")) for _tab in wp.tabs
            ]
        old_geo = _local_geometry(old_boundaries, wp.matrix)
        new_geo = _local_geometry(new_boundaries, matrix)
        kept: list[Tab] = []
        dropped: list[DroppedTab] = []
        for tab in wp.tabs:
            point = old_geo.get_point_at(tab.segment_index, tab.pos)
            closest = (
                new_geo.find_closest_point(point[0], point[1])
                if point is not None
                else None
            )
            distance = float("inf")
            if point is not None and closest is not None:
                index, t, new_point = closest
                distance = (
                    (new_point[0] - point[0]) ** 2
                    + (new_point[1] - point[1]) ** 2
                ) ** 0.5
                if distance <= TAB_TOLERANCE_MM:
                    kept.append(
                        replace(
                            tab,
                            segment_index=index,
                            pos=min(1.0, max(0.0, t)),
                        )
                    )
                    continue
            dropped.append(
                _dropped_tab(wp, old_boundaries, tab, world, distance)
            )
        return kept, dropped

    def _plan_addition(
        self,
        new: _Fresh,
        reference: tuple[WorkPiece, Matrix],
        anchor: Matrix,
        asset: SourceAsset,
        spec: ImportSpec,
        plan: _Plan,
    ) -> None:
        ref_wp, delta = reference
        wp = new.workpiece
        wp.matrix = delta @ anchor @ wp.matrix
        wp.source_segment = self._adopt_segment(wp, asset, spec, None)
        mode = spec.layer_import_mode
        owner = self._owner_for(ref_wp.parent, new.group_key)
        if owner is not None:
            plan.additions.append((owner, wp))
            if new.source_layer is not None:
                plan.new_layers.append(
                    (new.source_layer, wp, ref_wp, mode.value)
                )

    @staticmethod
    def _owner_for(
        reference: DocItem | None,
        group_key: tuple[str, ...],
    ) -> DocItem | None:
        """The item a newly added part belongs in.

        A part joins the group its file puts it in, which is the group
        the reference part's parent holds, or a group inside it. When
        the file moved the part to a group the document does not have,
        the nearest group the document does have takes it, so the part
        still lands where the reference part sits.
        """
        owner = reference
        for group_id in reversed(group_key):
            group = ReloadCmd._find_group(owner, group_id)
            if group is None:
                break
            owner = group
        return owner

    @staticmethod
    def _find_group(owner: DocItem | None, group_id: str) -> Group | None:
        """The imported group *group_id* at or below *owner*."""
        if not isinstance(owner, Group):
            return None
        if owner.import_group_id == group_id:
            return owner
        for child in owner.children:
            if isinstance(child, Group) and child.import_group_id == group_id:
                return child
        return None

    def _workflow_holding(self, reference: WorkPiece) -> Workflow | None:
        """The workflow a part already belongs to, if any.

        A part inside a group belongs to whichever workflow runs that
        group or one of its parts, which is the workflow a layer added
        next to it belongs in.
        """
        doc = self._editor.doc
        related: list[DocItem] = [reference]
        group = reference.parent
        if isinstance(group, Group):
            related.append(group)
        for workflow in doc.workflows:
            for item in related:
                if workflow.covers_workpiece(item.uid):
                    return workflow
        return None

    def _build_layer_steps(
        self,
        source_layer: SourceLayerInfo,
        wp: WorkPiece,
        target: WorkPiece | Group,
    ) -> list[Step]:
        """Builds the steps a reloaded layer adds, detached for the history.

        The step gets the same operation a new workflow for that layer
        would — the importer's settings, a colour rule, or the defaults
        for its parts — so a layer added by a reload behaves like one
        present when the document was created. It runs for *target*, the
        block the part belongs to, scoped to the layer. The caller adds
        the steps inside the reload transaction, which keeps the reload
        one undo step.
        """
        scratch = default_workflow("temporary")
        step_type = None
        color = source_layer.color if source_layer.name_is_color else None
        if color:
            preset = get_color_preset_mgr().get_preset(color)
            if preset is not None:
                step_type = preset.step_type
        if source_layer.settings:
            ItemAssembler.apply_settings_to_workflow(
                scratch,
                source_layer.name,
                source_layer.settings,
                step_type,
                source_layer.name_is_color,
                source_layer.layer_id,
            )
        else:
            self._editor.step.add_default_steps_for_workflow(
                scratch, [wp], force=True
            )
        steps = list(scratch.steps)
        scoped = StepTarget(target.uid, source_layer.target_scope)
        for step in steps:
            step.set_targets([scoped])
            if color and not step.color:
                step.set_color(color)
        scratch.set_children([])
        return steps

    @staticmethod
    def _added_target(plan: _Plan, wp: WorkPiece) -> WorkPiece | Group:
        """The block a new part is about to join, or the part itself.

        The steps of a new layer are built before the transaction inserts
        the part, so it has no parent yet. The block it will belong to is
        the owner recorded for its addition.
        """
        for owner, item in plan.additions:
            if item is wp and isinstance(owner, Group):
                return _physical_target(owner)
        return wp

    def _apply(self, asset: SourceAsset, plan: _Plan) -> None:
        name = _("Reload {name}").format(name=asset.name)
        assert plan.source_values is not None
        new_workflows = []
        workflow_pairs = []
        new_steps: list[tuple[Workflow, list[Step]]] = []
        doc = self._editor.doc
        target_setup = doc.setups[0]
        for source_layer, wp, reference, mode in plan.new_layers:
            if mode != LayerImportMode.NEW_WORKFLOWS.value:
                continue
            target = self._added_target(plan, wp)
            workflow = self._workflow_holding(reference)
            if workflow is not None:
                new_steps.append(
                    (
                        workflow,
                        self._build_layer_steps(source_layer, wp, target),
                    )
                )
                continue
            workflow = self._editor.workflow.create_for_source_layer(
                target_setup, source_layer, [target]
            )
            if workflow is not None:
                new_workflows.append(workflow)
                workflow_pairs.append((doc, workflow))
        if new_workflows:
            self._editor.step.add_default_steps_for_workflows(new_workflows)
        with self._editor.history_manager.transaction(name) as t:
            t.execute(ReplaceSourceDataCommand(asset, plan.source_values))
            for wp, state in plan.updates:
                t.execute(ReloadWorkPieceCommand(wp, state))
            for wp in plan.removals:
                t.execute(
                    ListItemCommand(
                        owner_obj=wp.parent,
                        item=wp,
                        undo_command="add_child",
                        redo_command="remove_child",
                    )
                )
            for owner, item in plan.additions:
                t.execute(
                    ListItemCommand(
                        owner_obj=owner,
                        item=item,
                        undo_command="remove_child",
                        redo_command="add_child",
                    )
                )
            for owner, workflow in workflow_pairs:
                t.execute(
                    ListItemCommand(
                        owner_obj=owner,
                        item=workflow,
                        undo_command="remove_child",
                        redo_command="add_child",
                    )
                )
            for workflow, steps in new_steps:
                for step in steps:
                    t.execute(
                        ListItemCommand(
                            owner_obj=workflow,
                            item=step,
                            undo_command="remove_child",
                            redo_command="add_child",
                        )
                    )
