from __future__ import annotations

import logging
from gettext import gettext as _
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

from raygeo.formats.pdf import read_info, read_layers
from raygeo.importing import (
    ImportMode,
    ImportSpec,
    LayerImportMode,
    import_pdf,
)

from ...core.source_asset import SourceAsset
from ...core.vectorization_spec import (
    LayerImportMode as UiLayerImportMode,
)
from ...core.vectorization_spec import (
    PassthroughSpec,
    TraceSpec,
    VectorizationSpec,
)
from ..assembler import ItemAssembler
from ..base_importer import Importer, ImporterFeature
from ..structures import (
    ImportManifest,
    ImportPayload,
    ImportResult,
    LayerGeometry,
    LayerInfo,
    LayoutItem,
    ParsingResult,
    VectorizationResult,
)
from .renderer import PDF_RENDERER

logger = logging.getLogger(__name__)

PT_TO_MM = 25.4 / 72.0


class PdfVectorImporter(Importer):
    """
    Imports vector data directly from PDF files using raygeo.

    Raygeo interprets the page's content stream and returns the painted
    paths, the optional-content layers, and the layout matrices for the
    resulting workpieces. Text, images and fills are ignored, matching
    the previous reader's behaviour.
    """

    label = "PDF (Vector Strategy)"
    mime_types = ()
    extensions = ()
    features: ClassVar[set[ImporterFeature]] = {
        ImporterFeature.DIRECT_VECTOR,
        ImporterFeature.LAYER_SELECTION,
    }

    def __init__(self, data: bytes, source_file: Path | None = None):
        super().__init__(data, source_file)

    def scan(self) -> ImportManifest:
        try:
            info = read_info(self.raw_data)
            layers = read_layers(self.raw_data)
            return ImportManifest(
                title=info.title or self.source_file.name,
                layers=[
                    LayerInfo(
                        id=layer.name,
                        name=layer.name,
                        default_active=layer.default_active,
                    )
                    for layer in layers
                ],
                natural_size_mm=(
                    info.width_pt * PT_TO_MM,
                    info.height_pt * PT_TO_MM,
                ),
                warnings=self._warnings,
                errors=self._errors,
            )
        except (ValueError, RuntimeError) as e:
            logger.warning(f"PDF scan failed for {self.source_file.name}: {e}")
            self.add_error(_("Could not read PDF: {}").format(e))
            return ImportManifest(
                title=self.source_file.name,
                errors=self._errors,
            )

    def parse(self) -> ParsingResult | None:
        result = self._run_import(PassthroughSpec())
        if result.parsed is None:
            return None
        return self._to_parsing_result(result.parsed)

    def vectorize(
        self,
        parse_result: ParsingResult,
        spec: VectorizationSpec,
    ) -> VectorizationResult:
        if not isinstance(spec, PassthroughSpec):
            spec = PassthroughSpec()
        result = self._run_import(spec)
        if result.vectorized is None:
            return VectorizationResult(
                geometries_by_layer={},
                source_parse_result=parse_result,
            )
        return self._to_vectorization_result(result.vectorized, parse_result)

    def create_source_asset(self, parse_result: ParsingResult) -> SourceAsset:
        _x, _y, w, h = parse_result.document_bounds
        width_mm = w * parse_result.native_unit_to_mm
        height_mm = h * parse_result.native_unit_to_mm

        return SourceAsset(
            source_file=self.source_file,
            original_data=self.raw_data,
            renderer=PDF_RENDERER,
            thumbnail_data=self._render_thumbnail_from_renderer(
                PDF_RENDERER, self.raw_data
            ),
            width_px=int(w),
            height_px=int(h),
            width_mm=width_mm,
            height_mm=height_mm,
        )

    def get_doc_items(
        self, vectorization_spec: VectorizationSpec | None = None
    ) -> ImportResult | None:
        spec = vectorization_spec or PassthroughSpec()
        if isinstance(spec, TraceSpec):
            spec = PassthroughSpec()
        result = self._run_import(spec)
        if result.parsed is None:
            return ImportResult(
                payload=None,
                parse_result=None,
                warnings=self._warnings,
                errors=self._errors,
            )

        parse_result = self._to_parsing_result(result.parsed)
        source_asset = self.create_source_asset(parse_result)
        self._stamp_importer_identity(source_asset)
        return self._assemble(result, parse_result, source_asset, spec)

    def get_doc_items_for_reimport(
        self,
        existing_source_asset: SourceAsset,
        vectorization_spec: VectorizationSpec,
    ) -> ImportResult | None:
        spec = vectorization_spec
        if isinstance(spec, TraceSpec):
            spec = PassthroughSpec()
        result = self._run_import(spec)
        if result.parsed is None:
            return ImportResult(
                payload=None,
                parse_result=None,
                warnings=self._warnings,
                errors=self._errors,
            )
        parse_result = self._to_parsing_result(result.parsed)
        return self._assemble(
            result,
            parse_result,
            existing_source_asset,
            spec,
        )

    def _run_import(self, spec: VectorizationSpec):
        try:
            result = import_pdf(self.raw_data, self._to_import_spec(spec))
        except (ValueError, RuntimeError, TypeError) as e:
            logger.exception("Failed to import PDF")
            self.add_error(_("Failed to parse PDF: {}").format(e))
            result = SimpleNamespace(
                manifest=None,
                parsed=None,
                vectorized=None,
                layout=[],
                warnings=[],
                errors=[str(e)],
            )
        self._warnings.extend(result.warnings)
        self._errors.extend(result.errors)
        return result

    @staticmethod
    def _to_import_spec(spec: VectorizationSpec) -> ImportSpec:
        if isinstance(spec, PassthroughSpec):
            mode = (
                LayerImportMode.FLATTEN
                if spec.layer_import_mode == UiLayerImportMode.FLATTEN
                else LayerImportMode.NEW_WORKFLOWS
            )
            return ImportSpec(
                mode=ImportMode.PASSTHROUGH,
                active_layer_ids=spec.active_layer_ids,
                layer_import_mode=mode,
                group_imported_layers=spec.group_imported_layers,
                ppi=spec.ppi,
            )
        return ImportSpec(mode=ImportMode.PASSTHROUGH)

    @staticmethod
    def _to_parsing_result(parsed) -> ParsingResult:
        untrimmed = parsed.untrimmed_document_bounds
        return ParsingResult(
            document_bounds=tuple(parsed.document_bounds),
            native_unit_to_mm=parsed.native_unit_to_mm,
            is_y_down=parsed.is_y_down,
            layers=[
                LayerGeometry(
                    layer_id=layer.layer_id,
                    name=layer.name,
                    content_bounds=tuple(layer.content_bounds),
                    color=layer.color,
                )
                for layer in parsed.layers
            ],
            world_frame_of_reference=tuple(parsed.world_frame_of_reference),
            background_world_transform=parsed.background_world_transform,
            untrimmed_document_bounds=(
                tuple(untrimmed) if untrimmed is not None else None
            ),
            geometry_is_relative_to_bounds=(
                parsed.geometry_is_relative_to_bounds
            ),
            is_cropped_to_content=parsed.is_cropped_to_content,
        )

    @staticmethod
    def _to_vectorization_result(
        vectorized, parse_result: ParsingResult
    ) -> VectorizationResult:
        return VectorizationResult(
            geometries_by_layer={
                layer_id: geometry
                for layer_id, geometry in vectorized.geometries_by_layer
            },
            source_parse_result=parse_result,
        )

    @staticmethod
    def _to_layout_item(item) -> LayoutItem:
        return LayoutItem(
            layer_id=item.layer_id,
            layer_name=item.layer_name,
            world_matrix=item.world_matrix,
            normalization_matrix=item.normalization_matrix,
            crop_window=tuple(item.crop_window),
            color=item.color,
            group_id=item.group_id,
            group_name=item.group_name,
            geometry=item.geometry,
        )

    def _assemble(
        self,
        result,
        parse_result: ParsingResult,
        source_asset: SourceAsset,
        spec: VectorizationSpec,
    ) -> ImportResult:
        vectorization_result = self._to_vectorization_result(
            result.vectorized, parse_result
        )
        layout_plan = [self._to_layout_item(item) for item in result.layout]
        assembler = ItemAssembler()
        items, source_layers = assembler.create_items(
            source_asset=source_asset,
            layout_plan=layout_plan,
            spec=spec,
            source_name=self.source_file.stem,
            geometries=vectorization_result.geometries_by_layer,
            document_bounds=parse_result.document_bounds,
        )
        payload = ImportPayload(
            source_asset, items, source_layers=source_layers
        )
        return ImportResult(
            payload=payload,
            parse_result=parse_result,
            vectorization_result=vectorization_result,
            warnings=self._warnings,
            errors=self._errors,
        )
