from __future__ import annotations

import logging
from dataclasses import replace
from gettext import gettext as _
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

from raygeo.formats.pdf.info import read_info, read_layers
from raygeo.importing import (
    ImportMode,
    ImportNoticeCode,
    import_pdf,
)
from raygeo.importing import (
    ImportSpec as RaygeoImportSpec,
)
from raygeo.importing import (
    LayerImportMode as RaygeoLayerImportMode,
)

from ...core.import_spec import ImportSpec, LayerImportMode
from ...core.source_asset import SourceAsset
from ...core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
    TraceSpec,
    VectorizationSpec,
)
from ..assembler import ItemAssembler
from ..base_importer import Importer, ImporterFeature
from ..structures import (
    DEFAULT_LAYER_ID,
    ImportManifest,
    ImportPayload,
    ImportResult,
    LayerGeometry,
    LayerInfo,
    LayoutItem,
    ParsingResult,
    Shape,
    ShapeGroup,
    SourceLayer,
    VectorizationResult,
)
from .renderer import PDF_RENDERER

logger = logging.getLogger(__name__)

PT_TO_MM = 25.4 / 72.0


class PdfVectorImporter(Importer):
    """
    Imports vector data directly from PDF files using raygeo.

    Raygeo interprets the page's content stream and returns the painted
    geometry, the optional-content layers and the layout matrices for the
    resulting workpieces. Text is converted to glyph outlines, using the
    font embedded in the file where present; images and fills are ignored.
    Pages are read in their displayed frame, so the crop box and rotation
    are applied. Content the reader skips or approximates is reported as
    structured notices and turned into translated warnings here.
    """

    label = "PDF (Vector Strategy)"
    mime_types = ()
    extensions = ()
    features: ClassVar[set[ImporterFeature]] = {
        ImporterFeature.DIRECT_VECTOR,
        ImporterFeature.LAYER_SELECTION,
        ImporterFeature.GEOMETRY_REPAIR,
    }

    #: What each notice says, in the language of the user. A notice
    #: without an entry is shown in the reader's English.
    NOTICE_MESSAGES: ClassVar[dict[ImportNoticeCode, str]] = {
        ImportNoticeCode.CONTENT_DAMAGED: _(
            "Unreadable tokens were skipped in the page content."
        ),
        ImportNoticeCode.PAGE_TOO_COMPLEX: _(
            "The page is too complex; part of it was not read."
        ),
        ImportNoticeCode.FORM_RECURSION: _(
            "A form XObject invokes itself and was skipped."
        ),
        ImportNoticeCode.GRAPHICS_STATE_DEPTH: _(
            "The graphics state is nested too deeply."
        ),
        ImportNoticeCode.DOTTED_LINES: _(
            "Dotted lines (zero-length dashes) are not imported."
        ),
        ImportNoticeCode.INLINE_IMAGES: _("Images are not imported."),
        ImportNoticeCode.PAGE_BOX_DEFAULTED: _(
            "The page has no usable MediaBox; a default size was assumed."
        ),
        ImportNoticeCode.FONT_NOT_EMBEDDED: _(
            "Font {detail} is not embedded; using a system font."
        ),
        ImportNoticeCode.FONT_UNSUPPORTED: _(
            "The font program of {detail} could not be read; using a "
            "system font."
        ),
        ImportNoticeCode.TEXT_UNSUPPORTED: _(
            "Text could not be imported: {detail}."
        ),
        ImportNoticeCode.GLYPH_MISSING: _(
            "Some glyphs of {detail} are not available in the embedded "
            "font; a system font was used."
        ),
        ImportNoticeCode.NO_VECTOR_GEOMETRY: _(
            "PDF contains no vector geometry."
        ),
        ImportNoticeCode.NO_PAGES: _("PDF file contains no pages."),
        ImportNoticeCode.ENCRYPTED: _("Could not read PDF: it is encrypted."),
        ImportNoticeCode.IMPORT_FAILED: _("Could not read PDF: {detail}"),
        ImportNoticeCode.MODE_UNSUPPORTED: _(
            "PDF trace vectorization is not part of the format reader."
        ),
    }
    layer_sources = (LayerSource.LAYERS, LayerSource.FLAT)

    def scan(self) -> ImportManifest:
        try:
            info = read_info(self.raw_data)
            layers = read_layers(self.raw_data)
            return ImportManifest(
                title=info.title or self.source_file.name,
                layers=self._layer_infos(layers),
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

    def _layer_infos(self, layers) -> list[LayerInfo]:
        """The layers the dialog should offer.

        A PDF without optional-content groups still holds its content in
        one layer; the vectorizer puts that content under the default
        layer id. Reporting it here is what lets the dialog list it.
        """
        if not layers:
            return [LayerInfo(id=DEFAULT_LAYER_ID, name=_("Page"))]
        return [
            LayerInfo(
                id=layer.name,
                name=layer.name,
                default_active=layer.default_active,
            )
            for layer in layers
        ]

    def parse(self) -> ParsingResult | None:
        result = self._run_import(ImportSpec(PassthroughSpec()))
        if result.parsed is None:
            return None
        return self._to_parsing_result(result.parsed)

    def vectorize(
        self,
        parse_result: ParsingResult,
        spec: VectorizationSpec,
    ) -> VectorizationResult:
        result = self._run_import(ImportSpec(spec))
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
            # The crop windows of the segments are expressed in this same
            # page frame, so these must keep the fractional part. Rounding
            # them to whole pixels would scale every crop against a frame
            # that is up to a pixel too small, which shows up as parts
            # whose image is shifted and slightly smaller than its outline.
            width_px=w,
            height_px=h,
            width_mm=width_mm,
            height_mm=height_mm,
        )

    def get_doc_items(
        self,
        spec: ImportSpec | None = None,
    ) -> ImportResult | None:
        import_spec = spec or ImportSpec(PassthroughSpec())
        if isinstance(import_spec.vectorization, TraceSpec):
            import_spec = replace(import_spec, vectorization=PassthroughSpec())
        result = self._run_import(import_spec)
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
        return self._assemble(result, parse_result, source_asset, import_spec)

    def get_doc_items_for_reimport(
        self,
        existing_source_asset: SourceAsset,
        spec: ImportSpec,
    ) -> ImportResult | None:
        if isinstance(spec.vectorization, TraceSpec):
            spec = replace(spec, vectorization=PassthroughSpec())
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

    def _run_import(self, spec: ImportSpec):
        key = self._import_cache_key(spec)
        if key not in self._import_cache:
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
                    errors=[],
                )
            self._record_notices(result.warnings, result.errors)
            self._import_cache[key] = result
        return self._import_cache[key]

    @staticmethod
    def _import_cache_key(spec: ImportSpec) -> tuple:
        vectorization = spec.vectorization
        if isinstance(vectorization, PassthroughSpec):
            return (
                spec.layer_import_mode,
                vectorization.layer_source,
                tuple(spec.active_layer_ids or ()),
                vectorization.ppi,
            )
        return (None,)

    def __init__(self, data: bytes, source_file: Path | None = None):
        super().__init__(data, source_file)
        self._import_cache: dict[tuple, Any] = {}

    def _record_notices(self, warnings, errors) -> None:
        """Turns the reader's notices into de-duplicated messages."""
        for notice in warnings:
            message = self._translate_notice(notice)
            if message not in self._warnings:
                self._warnings.append(message)
        for notice in errors:
            message = self._translate_notice(notice)
            if message not in self._errors:
                self._errors.append(message)

    @classmethod
    def _translate_notice(cls, notice) -> str:
        template = cls.NOTICE_MESSAGES.get(notice.code)
        if template is None:
            return notice.message
        if "{detail}" in template:
            if not notice.detail:
                return notice.message
            return template.format(detail=notice.detail)
        return template

    @staticmethod
    def _to_import_spec(spec: ImportSpec) -> RaygeoImportSpec:
        vectorization = spec.vectorization
        if isinstance(vectorization, PassthroughSpec):
            # The reader lays a page out by layer; a flat import is the
            # one case where it does not split them at all.
            if vectorization.layer_source is LayerSource.FLAT:
                mode = RaygeoLayerImportMode.FLATTEN
            elif spec.layer_import_mode is LayerImportMode.MAP_TO_EXISTING:
                mode = RaygeoLayerImportMode.MAP_TO_EXISTING
            else:
                mode = RaygeoLayerImportMode.NEW_WORKFLOWS
            return RaygeoImportSpec(
                mode=ImportMode.PASSTHROUGH,
                active_layer_ids=spec.active_layer_ids,
                layer_import_mode=mode,
                ppi=vectorization.ppi,
            )
        return RaygeoImportSpec(mode=ImportMode.PASSTHROUGH)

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
            nodes=[_to_node(node) for node in vectorized.nodes],
            layer_node_ids={
                layer_id: list(node_ids)
                for layer_id, node_ids in vectorized.layer_node_ids
            },
        )

    @staticmethod
    def _to_layout_item(item) -> LayoutItem:
        return LayoutItem(
            world_matrix=item.world_matrix,
            normalization_matrix=item.normalization_matrix,
            crop_window=tuple(item.crop_window),
            color=item.color,
            node_id=item.node_id,
            node_name=item.node_name,
            layer_ids=list(item.layer_ids),
            children=[
                PdfVectorImporter._to_layout_item(child)
                for child in item.children
            ],
            as_group=item.as_group,
            geometry=item.geometry,
        )

    def _assemble(
        self,
        result,
        parse_result: ParsingResult,
        source_asset: SourceAsset,
        spec: ImportSpec,
    ) -> ImportResult:
        vectorization_result = self._to_vectorization_result(
            result.vectorized, parse_result
        )
        layout_plan = [self._to_layout_item(item) for item in result.layout]
        assembler = ItemAssembler()
        items, workflows, source_layers = assembler.create_items(
            source_asset=source_asset,
            layout_plan=layout_plan,
            spec=spec,
            source_name=self.source_file.stem,
            geometries=vectorization_result.geometries_by_layer,
            document_bounds=parse_result.document_bounds,
            layers=[
                SourceLayer(
                    layer_id=layer.layer_id,
                    name=layer.name,
                    color=layer.color,
                    settings=vectorization_result.layer_settings.get(
                        layer.layer_id
                    ),
                    order=index,
                )
                for index, layer in enumerate(parse_result.layers)
            ],
        )
        payload = ImportPayload(
            source_asset,
            items,
            workflows=workflows,
            source_layers=source_layers,
        )
        return ImportResult(
            payload=payload,
            parse_result=parse_result,
            vectorization_result=vectorization_result,
            warnings=self._warnings,
            errors=self._errors,
        )


def _to_node(node) -> ShapeGroup | Shape:
    """One node of the reader's tree, as the importer's own node."""
    if node.geometry is not None:
        return Shape(shape_id=node.node_id, geometry=node.geometry)
    return ShapeGroup(
        group_id=node.node_id,
        name=node.name or _("Group"),
        children=[_to_node(child) for child in node.children],
    )
