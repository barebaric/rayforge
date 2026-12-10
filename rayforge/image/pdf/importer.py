import logging
from pathlib import Path
from typing import ClassVar

from ...core.source_asset import SourceAsset
from ...core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
    RunOrder,
    TraceSpec,
    VectorizationSpec,
)
from ..base_importer import Importer, ImporterFeature
from ..structures import (
    ImportManifest,
    ImportResult,
    ParsingResult,
    VectorizationResult,
)
from .pdf_trace import PdfTraceImporter
from .pdf_vector import PdfVectorImporter

logger = logging.getLogger(__name__)


class PdfImporter(Importer):
    """
    A Facade importer for PDF files.

    Routes the import request to either the Vector strategy (for direct
    path extraction) or the Trace strategy (for rendering and tracing),
    depending on the provided VectorizationSpec.
    """

    label = "PDF files"
    mime_types = ("application/pdf",)
    extensions = (".pdf",)
    native_mime_type = "application/pdf"
    features: ClassVar[set[ImporterFeature]] = {
        ImporterFeature.DIRECT_VECTOR,
        ImporterFeature.BITMAP_TRACING,
    }

    layer_sources = (LayerSource.LAYERS, LayerSource.FLAT)

    def __init__(self, data: bytes, source_file: Path | None = None):
        super().__init__(data, source_file)

    def scan(self) -> ImportManifest:
        return PdfVectorImporter(self.raw_data, self.source_file).scan()

    def get_doc_items(
        self,
        vectorization_spec: VectorizationSpec | None = None,
        run_order: RunOrder | None = None,
    ) -> ImportResult | None:
        spec_to_use = vectorization_spec
        if spec_to_use is None:
            spec_to_use = PassthroughSpec()

        if isinstance(spec_to_use, TraceSpec):
            logger.debug("PdfImporter: Delegating to PdfTraceImporter.")
            delegate = PdfTraceImporter(self.raw_data, self.source_file)
        else:
            logger.debug("PdfImporter: Delegating to PdfVectorImporter.")
            delegate = PdfVectorImporter(self.raw_data, self.source_file)

        import_result = delegate.get_doc_items(spec_to_use, run_order)

        if (
            import_result
            and import_result.payload
            and import_result.payload.source
        ):
            self._stamp_importer_identity(import_result.payload.source)

        if import_result:
            import_result.warnings.extend(self._warnings)
            import_result.errors.extend(self._errors)

        return import_result

    def parse(self) -> ParsingResult | None:
        raise NotImplementedError(
            "PdfImporter is a facade; parse is delegated via get_doc_items"
        )

    def vectorize(
        self, parse_result: ParsingResult, spec: VectorizationSpec
    ) -> VectorizationResult:
        raise NotImplementedError(
            "PdfImporter is a facade; vectorize is delegated via get_doc_items"
        )

    def create_source_asset(self, parse_result: ParsingResult) -> SourceAsset:
        raise NotImplementedError(
            "PdfImporter is a facade; create_source_asset is delegated"
        )

    def get_doc_items_for_reimport(
        self,
        existing_source_asset: SourceAsset,
        vectorization_spec: VectorizationSpec,
        run_order: RunOrder | None = None,
    ) -> ImportResult | None:
        if isinstance(vectorization_spec, TraceSpec):
            delegate = PdfTraceImporter(self.raw_data, self.source_file)
        else:
            delegate = PdfVectorImporter(self.raw_data, self.source_file)
        result = delegate.get_doc_items_for_reimport(
            existing_source_asset, vectorization_spec, run_order
        )
        if result:
            result.warnings.extend(self._warnings)
            result.errors.extend(self._errors)
        return result
