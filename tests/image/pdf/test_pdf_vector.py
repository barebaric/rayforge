import io
from pathlib import Path
from typing import cast

import cairo
import numpy as np
import pytest

from rayforge.core.doc import Doc
from rayforge.core.import_spec import ImportSpec
from rayforge.core.vectorization_spec import PassthroughSpec
from rayforge.core.workpiece import WorkPiece
from rayforge.image.pdf.pdf_vector import PdfVectorImporter


def create_pdf_with_line() -> bytes:
    """Create a PDF with a single line."""
    buf = io.BytesIO()
    surface = cairo.PDFSurface(buf, 100, 100)
    cr = cairo.Context(surface)
    cr.set_source_rgb(0, 0, 0)
    cr.move_to(10, 10)
    cr.line_to(90, 90)
    cr.stroke()
    surface.finish()
    buf.seek(0)
    return buf.getvalue()


def create_pdf_with_rectangle() -> bytes:
    """Create a PDF with a rectangle."""
    buf = io.BytesIO()
    surface = cairo.PDFSurface(buf, 100, 100)
    cr = cairo.Context(surface)
    cr.set_source_rgb(0, 0, 0)
    cr.rectangle(10, 10, 80, 80)
    cr.stroke()
    surface.finish()
    buf.seek(0)
    return buf.getvalue()


def create_pdf_with_bezier() -> bytes:
    """Create a PDF with a bezier curve."""
    buf = io.BytesIO()
    surface = cairo.PDFSurface(buf, 100, 100)
    cr = cairo.Context(surface)
    cr.set_source_rgb(0, 0, 0)
    cr.move_to(10, 50)
    cr.curve_to(30, 10, 70, 90, 90, 50)
    cr.stroke()
    surface.finish()
    buf.seek(0)
    return buf.getvalue()


def create_pdf_with_dashed_line() -> bytes:
    """Create a PDF with a dashed line."""
    buf = io.BytesIO()
    surface = cairo.PDFSurface(buf, 100, 100)
    cr = cairo.Context(surface)
    cr.set_source_rgb(0, 0, 0)
    cr.set_dash([10, 5], 0)
    cr.move_to(10, 50)
    cr.line_to(90, 50)
    cr.stroke()
    surface.finish()
    buf.seek(0)
    return buf.getvalue()


def create_pdf_with_dashed_bezier() -> bytes:
    """Create a PDF with a dashed bezier curve."""
    buf = io.BytesIO()
    surface = cairo.PDFSurface(buf, 100, 100)
    cr = cairo.Context(surface)
    cr.set_source_rgb(0, 0, 0)
    cr.set_dash([5, 3], 0)
    cr.move_to(10, 50)
    cr.curve_to(30, 10, 70, 90, 90, 50)
    cr.stroke()
    surface.finish()
    buf.seek(0)
    return buf.getvalue()


def create_pdf_with_circle() -> bytes:
    """Create a PDF with a circle (arcs)."""
    buf = io.BytesIO()
    surface = cairo.PDFSurface(buf, 100, 100)
    cr = cairo.Context(surface)
    cr.set_source_rgb(0, 0, 0)
    cr.arc(50, 50, 40, 0, 2 * 3.14159)
    cr.stroke()
    surface.finish()
    buf.seek(0)
    return buf.getvalue()


def create_empty_pdf() -> bytes:
    """Create an empty PDF with no drawings."""
    buf = io.BytesIO()
    surface = cairo.PDFSurface(buf, 100, 100)
    surface.finish()
    buf.seek(0)
    return buf.getvalue()


def create_pdf_with_fractional_page(
    width_pt: float,
    height_pt: float,
    filled: list[tuple[float, float, float, float]] | None = None,
) -> bytes:
    """Create a PDF whose page size in points is not a whole number.

    Cairo keeps the fractional size in the page's media box, which is
    what the vector reader reports back as the document bounds.
    """
    buf = io.BytesIO()
    surface = cairo.PDFSurface(buf, width_pt, height_pt)
    cr = cairo.Context(surface)
    cr.set_source_rgb(0, 0, 0)
    if not filled:
        cr.move_to(0, 0)
        cr.line_to(width_pt, height_pt)
        cr.stroke()
    else:
        for x0, y0, x1, y1 in filled:
            cr.rectangle(x0, y0, x1 - x0, y1 - y0)
        cr.fill()
    surface.finish()
    buf.seek(0)
    return buf.getvalue()


@pytest.fixture
def pdf_with_line() -> bytes:
    return create_pdf_with_line()


@pytest.fixture
def pdf_with_rectangle() -> bytes:
    return create_pdf_with_rectangle()


@pytest.fixture
def pdf_with_bezier() -> bytes:
    return create_pdf_with_bezier()


@pytest.fixture
def pdf_with_dashed_line() -> bytes:
    return create_pdf_with_dashed_line()


@pytest.fixture
def pdf_with_dashed_bezier() -> bytes:
    return create_pdf_with_dashed_bezier()


@pytest.fixture
def pdf_with_circle() -> bytes:
    return create_pdf_with_circle()


@pytest.fixture
def empty_pdf() -> bytes:
    return create_empty_pdf()


class TestPdfVectorImporterScan:
    def test_scan_returns_manifest(self, pdf_with_line: bytes):
        importer = PdfVectorImporter(pdf_with_line, Path("test.pdf"))
        manifest = importer.scan()

        assert manifest.title == "test.pdf"
        assert manifest.natural_size_mm is not None
        assert len(manifest.errors) == 0

    def test_scan_returns_correct_dimensions(self, pdf_with_line: bytes):
        importer = PdfVectorImporter(pdf_with_line)
        manifest = importer.scan()

        expected_width = 100 * 25.4 / 72
        expected_height = 100 * 25.4 / 72
        assert manifest.natural_size_mm == pytest.approx(
            (expected_width, expected_height), rel=1e-3
        )

    def test_scan_handles_invalid_data(self):
        importer = PdfVectorImporter(b"not a pdf", Path("invalid.pdf"))
        manifest = importer.scan()

        assert len(manifest.errors) > 0


class TestPdfVectorImporterParse:
    def test_parse_returns_result(self, pdf_with_line: bytes):
        importer = PdfVectorImporter(pdf_with_line)
        result = importer.parse()

        assert result is not None
        assert result.document_bounds == (0.0, 0.0, 100.0, 100.0)
        assert len(result.layers) == 1

    def test_parse_handles_invalid_data(self):
        importer = PdfVectorImporter(b"not a pdf")
        result = importer.parse()

        assert result is None
        assert len(importer._errors) > 0


class TestPdfVectorImporterVectorize:
    def test_vectorize_extracts_line(self, pdf_with_line: bytes):
        importer = PdfVectorImporter(pdf_with_line)
        parse_result = importer.parse()
        assert parse_result is not None

        vectorize_result = importer.vectorize(parse_result, PassthroughSpec())
        assert vectorize_result is not None

        geo = vectorize_result.geometries_by_layer.get("__default__")
        assert geo is not None
        assert not geo.is_empty()

    def test_vectorize_extracts_rectangle(self, pdf_with_rectangle: bytes):
        importer = PdfVectorImporter(pdf_with_rectangle)
        parse_result = importer.parse()
        assert parse_result is not None

        vectorize_result = importer.vectorize(parse_result, PassthroughSpec())
        geo = vectorize_result.geometries_by_layer.get("__default__")
        assert geo is not None
        assert not geo.is_empty()

    def test_vectorize_extracts_bezier(self, pdf_with_bezier: bytes):
        importer = PdfVectorImporter(pdf_with_bezier)
        parse_result = importer.parse()
        assert parse_result is not None

        vectorize_result = importer.vectorize(parse_result, PassthroughSpec())
        geo = vectorize_result.geometries_by_layer.get("__default__")
        assert geo is not None
        assert not geo.is_empty()

    def test_vectorize_extracts_circle_as_beziers(
        self, pdf_with_circle: bytes
    ):
        importer = PdfVectorImporter(pdf_with_circle)
        parse_result = importer.parse()
        assert parse_result is not None

        vectorize_result = importer.vectorize(parse_result, PassthroughSpec())
        geo = vectorize_result.geometries_by_layer.get("__default__")
        assert geo is not None
        assert not geo.is_empty()

    def test_vectorize_empty_pdf_returns_empty_geometry(
        self, empty_pdf: bytes
    ):
        importer = PdfVectorImporter(empty_pdf)
        parse_result = importer.parse()
        assert parse_result is not None

        vectorize_result = importer.vectorize(parse_result, PassthroughSpec())
        geo = vectorize_result.geometries_by_layer.get("__default__")
        assert geo is not None
        assert geo.is_empty()


class TestDashExpansion:
    def test_dashed_line_creates_multiple_segments(
        self, pdf_with_dashed_line: bytes
    ):
        importer = PdfVectorImporter(pdf_with_dashed_line)
        parse_result = importer.parse()
        assert parse_result is not None

        vectorize_result = importer.vectorize(parse_result, PassthroughSpec())
        geo = vectorize_result.geometries_by_layer.get("__default__")
        assert geo is not None
        assert not geo.is_empty()

        segments = list(geo.segments())
        assert len(segments) > 1, "Dashed line should create multiple segments"

    def test_solid_line_creates_single_segment(self, pdf_with_line: bytes):
        importer = PdfVectorImporter(pdf_with_line)
        parse_result = importer.parse()
        assert parse_result is not None

        vectorize_result = importer.vectorize(parse_result, PassthroughSpec())
        geo = vectorize_result.geometries_by_layer.get("__default__")
        assert geo is not None

        segments = list(geo.segments())
        assert len(segments) == 1, "Solid line should create single segment"

    def test_dashed_bezier_creates_multiple_segments(
        self, pdf_with_dashed_bezier: bytes
    ):
        importer = PdfVectorImporter(pdf_with_dashed_bezier)
        parse_result = importer.parse()
        assert parse_result is not None

        vectorize_result = importer.vectorize(parse_result, PassthroughSpec())
        geo = vectorize_result.geometries_by_layer.get("__default__")
        assert geo is not None
        assert not geo.is_empty()

        segments = list(geo.segments())
        assert len(segments) > 1, (
            "Dashed bezier should create multiple segments"
        )


class TestFractionalPageFrame:
    """The source frame must keep the page's fractional point size.

    A segment's crop window is expressed in the same frame as the page,
    so rounding that frame to whole pixels makes every crop render a
    slightly different area than its vector shape covers. Split parts
    then show an image that is smaller and offset against its outline.
    """

    def test_source_frame_matches_the_page_extent(self):
        page_w, page_h = 192.755906, 133.228346
        data = create_pdf_with_fractional_page(page_w, page_h)
        importer = PdfVectorImporter(data, Path("fractional.pdf"))

        result = importer.get_doc_items(ImportSpec(PassthroughSpec()))
        assert result is not None
        assert result.payload is not None
        assert result.parse_result is not None

        source = result.payload.source
        _x, _y, bounds_w, bounds_h = result.parse_result.document_bounds
        assert source.width_px == pytest.approx(bounds_w)
        assert source.height_px == pytest.approx(bounds_h)
        assert source.width_px is not None
        assert source.width_px != int(source.width_px)

    def test_split_part_renders_the_whole_of_its_crop(self):
        """A part's render must fill the shape its geometry claims."""
        page_w, page_h = 192.755906, 133.228346
        rects = [(10.0, 10.0, 40.0, 40.0), (120.0, 60.0, 170.0, 100.0)]
        data = create_pdf_with_fractional_page(page_w, page_h, filled=rects)
        importer = PdfVectorImporter(data, Path("fractional.pdf"))

        result = importer.get_doc_items(ImportSpec(PassthroughSpec()))
        assert result is not None
        assert result.payload is not None
        workpiece = cast(WorkPiece, result.payload.items[0])

        doc = Doc()
        doc.add_asset(result.payload.source)
        doc.add_child(workpiece)

        boundaries = workpiece.boundaries
        assert boundaries is not None
        parts = workpiece.apply_split(boundaries.split_into_components())
        assert len(parts) == len(rects)

        for part in parts:
            doc.add_child(part)
            width = 1000
            height = max(1, round(width * part.size[1] / part.size[0]))
            image = part.get_processed_image(width, height)
            assert image is not None

            pixels = np.frombuffer(
                image.write_to_memory(), dtype=np.uint8
            ).reshape(image.height, image.width, image.bands)
            gray = pixels[..., :3].mean(axis=2)
            rows, columns = np.nonzero(gray < 128)
            assert len(columns) > 0

            # The geometry is normalized to its own bounding box, so the
            # ink has to cover it. A frame rounded down leaves a gap.
            assert columns.min() / image.width == pytest.approx(0.0, abs=0.005)
            assert (columns.max() + 1) / image.width == pytest.approx(
                1.0, abs=0.005
            )
            assert 1 - (rows.max() + 1) / image.height == pytest.approx(
                0.0, abs=0.005
            )
            assert 1 - rows.min() / image.height == pytest.approx(
                1.0, abs=0.005
            )
            doc.remove_child(part)
