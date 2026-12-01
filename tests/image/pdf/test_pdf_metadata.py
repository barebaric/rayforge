import base64
import io

import cairo
import pytest

from rayforge.image.pdf.metadata import PdfInfoError, read_pdf_info

# A 100x50 pt PDF with an AES-256 user password, generated once so the
# test does not depend on a PDF-writing library.
_ENCRYPTED_PDF = base64.b64decode(
    "JVBERi0xLjcKJcK1wrYKJSBXcml0dGVuIGJ5IE11UERGIDEuMjguMgoKMSAwIG9i"
    "ago8PC9UeXBlL0NhdGFsb2cvUGFnZXMgMiAwIFIvSW5mbzw8L1Byb2R1Y2VyPDUw"
    "RTBFOTJDQUU1NEU1OTYwMkY1NzExMzgyMDRENEFEOEQ5ODBDQ0M5QjY4MzNDREEw"
    "ODhDQTRCN0EyQTM1NDM+Pj4+PgplbmRvYmoKCjIgMCBvYmoKPDwvVHlwZS9QYWdl"
    "cy9Db3VudCAxL0tpZHNbNCAwIFJdPj4KZW5kb2JqCgozIDAgb2JqCjw8Pj4KZW5k"
    "b2JqCgo0IDAgb2JqCjw8L1R5cGUvUGFnZS9NZWRpYUJveFswIDAgMTAwIDUwXS9S"
    "b3RhdGUgMC9SZXNvdXJjZXMgMyAwIFIvUGFyZW50IDIgMCBSPj4KZW5kb2JqCgp4"
    "cmVmCjAgNQowMDAwMDAwMDAwIDY1NTM1IGYgCjAwMDAwMDAwNDIgMDAwMDAgbiAK"
    "MDAwMDAwMDE3MiAwMDAwMCBuIAowMDAwMDAwMjI0IDAwMDAwIG4gCjAwMDAwMDAy"
    "NDUgMDAwMDAgbiAKCnRyYWlsZXIKPDwvU2l6ZSA1L1Jvb3QgMSAwIFIvSURbPDIx"
    "QzNCNzc1MjBDMkIzQzI5OUMyODQyREMzOERDMzhCPjxGNjc4RjM2NEY1MjAwNEJD"
    "MEQ1NEU1MDM2NjcwQzYzRD5dL0VuY3J5cHQ8PC9GaWx0ZXIvU3RhbmRhcmQvUiA2"
    "L1YgNS9MZW5ndGggMjU2L1AgLTQvRW5jcnlwdE1ldGFkYXRhIHRydWUvU3RtRi9T"
    "dGRDRi9TdHJGL1N0ZENGL0NGPDwvU3RkQ0Y8PC9BdXRoRXZlbnQvRG9jT3Blbi9D"
    "Rk0vQUVTVjMvTGVuZ3RoIDMyPj4+Pi9PPEU0NEYyNjkzNDJGRUU3MkJFNzE1QUE3"
    "MTVEQ0VDM0JDMzg5MUY2QTQ4RUNGRUMxRTZEMkJEOEIyRkEzNkU5NzAwMDdEMzM3"
    "Rjc3REJCRjA0Qjg0QzY0MjQ0MzdFM0I4Nj4vVTw5NDIzNUI0QjU1RTFDOTMxOUY0"
    "MTcxRjNEMkY4MjVGRTNDMDVCM0FFNjhBNzU5REZGNEQ4MjNFNTc3NTc4MUI4RkQ2"
    "NTM2Rjg0RDU1NDI1NkFENTJBRTg4RDU4ODI4REQ+L09FPEY5RjFCNjM4NDdGMDMz"
    "ODdEMTgyOTI0QjM4ODIyOTkyMDZGQTFFNzkxRUYzQTE5N0MyMjlFQTIyQjQ1RkND"
    "QTM+L1VFPDgxREM2RjgzREQ4REM4OTBEMTU3RENDOTdGMkU3MDA2NzgyQUM4RTdF"
    "OEE3NTA5NTVENEQ4MUM5NjM3REI1OUY+L1Blcm1zPDYzQzQxNTU5OTNDRTBGNjU5"
    "REQ5NkY0NEQ2MTA4QjRBPj4+Pj4Kc3RhcnR4cmVmCjMzNQolJUVPRgo="
)


def _make_pdf(
    width: float = 100,
    height: float = 50,
    title: str | None = None,
) -> bytes:
    buffer = io.BytesIO()
    surface = cairo.PDFSurface(buffer, width, height)
    if title is not None:
        surface.set_metadata(cairo.PDF_METADATA_TITLE, title)
    context = cairo.Context(surface)
    context.set_source_rgb(0, 0, 0)
    context.rectangle(1, 1, 10, 10)
    context.fill()
    surface.finish()
    return buffer.getvalue()


def test_read_pdf_info_returns_page_size_and_title():
    info = read_pdf_info(_make_pdf(title="Calibration card"))

    assert info.page_count == 1
    assert info.width_pt == pytest.approx(100.0)
    assert info.height_pt == pytest.approx(50.0)
    assert info.title == "Calibration card"


def test_read_pdf_info_without_title_returns_none():
    info = read_pdf_info(_make_pdf())

    assert info.title is None


def test_read_pdf_info_rejects_invalid_data():
    with pytest.raises(PdfInfoError):
        read_pdf_info(b"not a pdf")


def test_read_pdf_info_rejects_encrypted_pdf():
    with pytest.raises(PdfInfoError, match="encrypted"):
        read_pdf_info(_ENCRYPTED_PDF)
