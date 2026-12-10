import inspect
import logging
import mimetypes
from pathlib import Path

from ..core.import_spec import ImportSpec
from ..core.item import DocItem
from ..core.source_asset import SourceAsset
from ..core.vectorization_spec import PassthroughSpec
from ..core.workpiece import WorkPiece
from .base_exporter import BaseExporter
from .base_importer import (
    Importer,
    ImporterFeature,
)
from .base_renderer import Renderer
from .bitmap.importer import GifImporter, TiffImporter, WebpImporter
from .bitmap.renderer import BITMAP_RENDERER
from .bmp.importer import BmpImporter
from .bmp.renderer import BMP_RENDERER
from .coreldraw.exporter import (
    CorelDrawExporter,
    MultiGeometryCorelDrawExporter,
)
from .coreldraw.importer import CorelDrawImporter
from .coreldraw.renderer import CDR_RENDERER
from .dxf.exporter import GeometryDxfExporter
from .dxf.importer import DxfImporter
from .dxf.renderer import DXF_RENDERER
from .gcode.importer import GcodeImporter
from .gcode.renderer import GCODE_RENDERER
from .hpgl.importer import HpglImporter
from .hpgl.renderer import HPGL_RENDERER
from .jpg.importer import JpgImporter
from .jpg.renderer import JPG_RENDERER
from .lightburn.importer import LightBurnImporter
from .lightburn.renderer import LIGHTBURN_RENDERER
from .material_test_grid_renderer import MaterialTestRenderer
from .ops_renderer import OPS_RENDERER
from .pdf.importer import PdfImporter
from .pdf.renderer import PDF_RENDERER
from .png.importer import PngImporter
from .png.renderer import PNG_RENDERER
from .postscript.importer import AiImporter, EpsImporter
from .procedural.renderer import PROCEDURAL_RENDERER
from .registry import (
    exporter_registry,
    importer_registry,
    renderer_registry,
)
from .ruida.importer import RuidaImporter
from .ruida.renderer import RUIDA_RENDERER
from .structures import (
    ImportManifest,
    ImportPayload,
    ImportResult,
    LayerInfo,
    ParsingResult,
)
from .svg.exporter import GeometrySvgExporter
from .svg.importer import SvgImporter
from .svg.renderer import SVG_RENDERER

logger = logging.getLogger(__name__)


def isimporter(obj):
    return (
        inspect.isclass(obj)
        and issubclass(obj, Importer)
        and obj is not Importer
    )


for name, obj in list(locals().items()):
    if isimporter(obj):
        importer_registry.register(obj)


def isexporter(obj):
    return (
        inspect.isclass(obj)
        and issubclass(obj, BaseExporter)
        and obj is not BaseExporter
    )


for name, obj in list(locals().items()):
    if isexporter(obj):
        exporter_registry.register(obj)


def _hydrate_workpieces_for_preview(
    items: list["DocItem"], source: "SourceAsset"
):
    """
    Recursively finds all WorkPieces in a list of items and attaches the
    transient renderer and data required for previews.
    """
    for item in items:
        if isinstance(item, WorkPiece):
            item._renderer = source.renderer
            # Set the transient data, preferring the processed version
            # (e.g., cropped SVG) if it exists.
            item._data = source.base_render_data or source.original_data

        # Recurse into children of containers (like Groups)
        if hasattr(item, "children") and item.children:
            _hydrate_workpieces_for_preview(item.children, source)


def import_file_from_bytes(
    file_data: bytes,
    source_file_name: str,
    mime_type: str,
    spec: ImportSpec | None = None,
) -> ImportPayload | None:
    """
    Imports a file from raw byte data. Used for previews and in-memory
    operations where a file path is not available or desirable.

    Args:
        file_data: The raw bytes of the file.
        source_file_name: The original name of the file (for context).
        mime_type: The MIME type to determine the importer.
        spec: An optional ImportSpec. None lets the importer use its
              default vectorization and document choices.

    Returns:
        An ImportPayload or None on failure.
    """
    logger.debug(
        f"import_file_from_bytes: file_data_len={len(file_data)}, "
        f"source_file_name={source_file_name}, mime_type={mime_type}"
    )
    importer_class = importer_registry.get_by_mime_type(mime_type)
    if not importer_class:
        logger.error(f"No importer found for MIME type: {mime_type}")
        return None

    try:
        source_file = Path(source_file_name)
        importer = importer_class(file_data, source_file=source_file)

        # If no spec is given (e.g., initial preview), default to Passthrough
        spec_to_use = spec or ImportSpec(PassthroughSpec())

        import_result = importer.get_doc_items(spec_to_use)

        if not import_result:
            return None

        payload = import_result.payload
        # Hydrate the temporary WorkPiece(s) with a direct renderer AND data
        # link so they can be rendered without being part of a full document.
        if payload and payload.source:
            _hydrate_workpieces_for_preview(payload.items, payload.source)

        return payload
    except Exception as e:
        logger.error(
            f"Importer {importer_class.__name__} "
            f"failed for {source_file_name}",
            exc_info=e,
        )
        return None


def import_file(
    source: Path | bytes,
    mime_type: str | None = None,
    spec: ImportSpec | None = None,
) -> ImportPayload | None:
    """
    A high-level convenience function to import a file from a path or raw
    data. It automatically determines the correct importer to use.

    The importer is chosen based on this priority:
    1. The provided `mime_type` override.
    2. The MIME type guessed from the filename (if `source` is a Path).
    3. The file extension (if `source` is a Path).

    Args:
        source: The pathlib.Path to the file or the raw bytes data.
        mime_type: An optional MIME type to force a specific importer.
        spec: An optional ImportSpec. None lets the importer use its
              default vectorization and document choices.

    Returns:
        An ImportPayload containing the source and doc items, or None if
        the import fails or no suitable importer is found.
    """
    # If source is a path and no override is given, guess the MIME type.
    if isinstance(source, Path) and not mime_type:
        mime_type, _ = mimetypes.guess_type(source)

    # 1. Determine importer class
    importer_class: type[Importer] | None = None
    if mime_type:
        importer_class = importer_registry.get_by_mime_type(mime_type)

    if not importer_class and isinstance(source, Path):
        file_extension = source.suffix.lower()
        if file_extension:
            importer_class = importer_registry.get_by_extension(file_extension)

    if not importer_class:
        logger.error(f"No importer found for source: {source}")
        return None

    # 2. Prepare data and source path
    if isinstance(source, Path):
        source_file = source
        try:
            file_data = source.read_bytes()
        except OSError as e:
            logger.error(f"Could not read file {source}: {e}")
            return None
    else:  # is bytes
        source_file = Path("Untitled")
        file_data = source

    logger.debug(
        f"import_file: file_data_len={len(file_data)}, "
        f"source_file={source_file}, mime_type={mime_type}"
    )

    # 3. Execute importer
    try:
        importer = importer_class(file_data, source_file=source_file)
        import_result = importer.get_doc_items(spec)
        # Unpack the result to return only the payload, maintaining the API
        return import_result.payload if import_result else None
    except Exception as e:
        logger.error(
            f"Importer {importer_class.__name__} failed for {source_file}",
            exc_info=e,
        )
        return None


_RENDERERS = [
    BITMAP_RENDERER,
    BMP_RENDERER,
    CDR_RENDERER,
    DXF_RENDERER,
    GCODE_RENDERER,
    HPGL_RENDERER,
    LIGHTBURN_RENDERER,
    PROCEDURAL_RENDERER,
    JPG_RENDERER,
    MaterialTestRenderer(),
    OPS_RENDERER,
    PNG_RENDERER,
    PDF_RENDERER,
    RUIDA_RENDERER,
    SVG_RENDERER,
]

for renderer in _RENDERERS:
    renderer_registry.register(renderer)


def get_renderer_for_asset(asset_type: str) -> Renderer | None:
    """Get the renderer for an asset type."""
    return renderer_registry.get(asset_type)


__all__ = [
    "AiImporter",
    "BmpImporter",
    "CorelDrawExporter",
    "CorelDrawImporter",
    "DxfImporter",
    "EpsImporter",
    "GcodeImporter",
    "GeometryDxfExporter",
    "GeometrySvgExporter",
    "GifImporter",
    "HpglImporter",
    "ImportManifest",
    "ImportPayload",
    "ImportResult",
    "ImporterFeature",
    "JpgImporter",
    "LayerInfo",
    "LightBurnImporter",
    "MultiGeometryCorelDrawExporter",
    "ParsingResult",
    "PdfImporter",
    "PngImporter",
    "RuidaImporter",
    "SvgImporter",
    "TiffImporter",
    "WebpImporter",
    "exporter_registry",
    "get_renderer_for_asset",
    "import_file",
    "import_file_from_bytes",
    "importer_registry",
    "renderer_registry",
]
