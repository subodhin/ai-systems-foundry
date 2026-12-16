import logging
import time
from io import BytesIO
from typing import Dict, List, Any

import fitz
from PIL import Image

from components.rag_engineering.ocr.ocr_engine import OCREngine

logger = logging.getLogger(__name__)


class PDFExtractor:
    def __init__(self, ocr_engine: OCREngine = None):
        self.ocr_engine = ocr_engine or OCREngine()

    @staticmethod
    def _has_sufficient_text(text: str) -> bool:
        """Avoid OCR for pages with a useful amount of native text."""
        usable = "".join(character for character in text if character.isalnum())
        words = text.split()
        return len(usable) >= 20 and len(words) >= 3

    def validate_file(self, file_bytes: bytes) -> bool:
        """Validate PDF content."""
        logger.debug("Validating PDF file. started at:::::::::::::::::::::::::::::::::: %s", time.strftime("%Y-%m-%d %H:%M:%S"))

        if not file_bytes:
            logger.error("Empty PDF file<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
            raise ValueError("Empty PDF file.")

        if not file_bytes.startswith(b"%PDF"):
            logger.error("Invalid PDF file<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
            raise ValueError("Invalid PDF file.")

        return True

    def extract_pages(self, file_bytes: bytes) -> List[Dict[str, Any]]:
        """Extract text page by page."""
        started = time.perf_counter()
        logger.info("PDF extraction started")
        pages = []

        try:
            self.validate_file(file_bytes)
            with fitz.open(
                stream=file_bytes,
                filetype="pdf"
            ) as document:

                for page_number, page in enumerate(document, start=1):
                    native_text = page.get_text("text").strip()
                    sufficient = self._has_sufficient_text(native_text)
                    logger.info(
                        "Page %d native extraction: %d characters; sufficient text::::::::::::::::::::::::::::::::::::::::::::::::::: %s",
                        page_number, len(native_text), sufficient,
                    )
                    logger.info(
                        "Page %d native extraction: %d characters; sufficient text::::::::::::::::::::::::::::::::::::::::::::::::::: %s",
                        page_number, len(native_text), sufficient,
                    )
                    method = "native"
                    text = native_text
                    if not sufficient:
                        logger.info("Page %d OCR fallback triggered:::::::::::::::::::::::::::::::::::::::::::::::::::", page_number)
                        ocr_started = time.perf_counter()
                        try:
                            pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                            with Image.open(BytesIO(pixmap.tobytes("png"))) as image:
                                ocr_text = self.ocr_engine.extract_text(image)
                            logger.info(
                                "Page %d OCR completed ::::::::::::::::::::::::::::::::::::::::::::in %.3f seconds (success: %s)",
                                page_number, time.perf_counter() - ocr_started, bool(ocr_text.strip()),
                            )
                            if ocr_text.strip():
                                text = ocr_text.strip()
                                method = "ocr"
                        except Exception as exc:
                            logger.warning("Page %d OCR fallback failed: %s", page_number, exc)

                    pages.append({
                        "page_number": page_number,
                        "text": text,
                        "extraction_method": method,
                    })

        except Exception as exc:
            raise ValueError(f"PDF extraction failed: {exc}") from exc

        finally:
            logger.info("PDF extraction finished in %.3f seconds", time.perf_counter() - started)

        return pages

    def extract(self, file_bytes: bytes) -> str:
        """Extract complete document text."""

        pages = self.extract_pages(file_bytes)

        return "\n\n".join(
            page["text"] for page in pages
        )

    def get_metadata(self, file_bytes: bytes) -> Dict[str, Any]:
        """Extract PDF metadata."""

        logger.info("Extracting PDF metadata. started at:::::::::::::::::::::::::::::::::: %s", time.strftime("%Y-%m-%d %H:%M:%S"))

        self.validate_file(file_bytes)

        try:
            with fitz.open(
                stream=file_bytes,
                filetype="pdf"
            ) as document:

                return {
                    "page_count": len(document),
                    "title": document.metadata.get("title"),
                    "author": document.metadata.get("author"),
                    "subject": document.metadata.get("subject"),
                    "is_encrypted": document.is_encrypted
                }

        except Exception as exc:
            raise ValueError(f"Metadata extraction failed: {exc}") from exc
