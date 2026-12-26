"""Tests for native and OCR-backed PDF extraction."""

from io import BytesIO

import fitz
import pytest
import pytesseract
from PIL import Image, ImageDraw, ImageFont

from components.rag_engineering.pdf_ingestion.extractor import PDFExtractor


def _native_pdf(text_pages):
    document = fitz.open()
    for text in text_pages:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=14)
    return document.tobytes()


def _scanned_pdf():
    image = Image.new("RGB", (1200, 260), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 70), "Scanned document content for OCR extraction", fill="black",
              font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 42))
    image_buffer = BytesIO()
    image.save(image_buffer, format="PNG")

    document = fitz.open()
    page = document.new_page(width=600, height=130)
    page.insert_image(page.rect, stream=image_buffer.getvalue())
    return document.tobytes()


def _require_tesseract():
    try:
        pytesseract.get_tesseract_version()
    except (pytesseract.TesseractNotFoundError, OSError):
        pytest.skip("Tesseract executable is not installed")


def test_digital_pdf_uses_native_extraction():
    pages = PDFExtractor().extract_pages(_native_pdf(["Digitally generated PDF text is available."]))

    assert len(pages) == 1
    assert pages[0]["page_number"] == 1
    assert pages[0]["extraction_method"] == "native"
    assert "Digitally generated PDF" in pages[0]["text"]


def test_scanned_pdf_uses_ocr():
    _require_tesseract()

    page = PDFExtractor().extract_pages(_scanned_pdf())[0]

    assert page["extraction_method"] == "ocr"
    assert "scanned" in page["text"].lower()
    assert "extraction" in page["text"].lower()


def test_mixed_pdf_selects_method_per_page():
    _require_tesseract()
    document = fitz.open()
    native_page = document.new_page()
    native_page.insert_text((72, 72), "This digital page has sufficient native text.", fontsize=14)
    scanned_page_document = fitz.open(stream=_scanned_pdf(), filetype="pdf")
    document.insert_pdf(scanned_page_document)

    pages = PDFExtractor().extract_pages(document.tobytes())

    assert [page["extraction_method"] for page in pages] == ["native", "ocr"]
    assert [page["page_number"] for page in pages] == [1, 2]


def test_ocr_failure_is_reported_without_claiming_native_text():
    class EmptyOCREngine:
        def extract_text(self, image):
            return ""

    document = fitz.open()
    document.new_page()
    pages = PDFExtractor(ocr_engine=EmptyOCREngine()).extract_pages(document.tobytes())

    assert pages[0]["text"] == ""
    assert pages[0]["extraction_method"] == "ocr_failed"


@pytest.mark.parametrize("contents, message", [(b"", "Empty"), (b"not a PDF", "Invalid")])
def test_empty_or_invalid_pdf_raises(contents, message):
    with pytest.raises(ValueError, match=message):
        PDFExtractor().extract_pages(contents)


def test_malformed_pdf_raises_value_error():
    with pytest.raises(ValueError, match="PDF extraction failed"):
        PDFExtractor().extract_pages(b"%PDF malformed")
