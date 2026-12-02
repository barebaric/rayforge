"""PDF metadata access shared by the PDF importers and renderers."""

from __future__ import annotations

from dataclasses import dataclass

from raygeo.formats.pdf.info import read_info


class PdfInfoError(Exception):
    """Raised when a PDF cannot be read for basic metadata."""


@dataclass(frozen=True)
class PdfInfo:
    """Basic metadata from a PDF document."""

    page_count: int
    width_pt: float
    height_pt: float
    title: str | None


def read_pdf_info(data: bytes) -> PdfInfo:
    """
    Reads the page count, first-page mediabox size, and document title.

    Dimensions are returned in PDF points. A document without pages is
    reported with a page count of zero and zero dimensions.

    Raises:
        PdfInfoError: If the data is not a readable, unencrypted PDF.
    """
    try:
        info = read_info(data)
    except Exception as e:
        raise PdfInfoError(str(e)) from e

    return PdfInfo(
        page_count=info.page_count,
        width_pt=info.width_pt,
        height_pt=info.height_pt,
        title=info.title,
    )
