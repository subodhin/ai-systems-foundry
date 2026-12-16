import fitz
from typing import Dict, List, Any

import logging
import time

import fitz

logger = logging.getLogger(__name__)


class PDFExtractor:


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

        self.validate_file(file_bytes)

        pages = []

        try:
            with fitz.open(
                stream=file_bytes,
                filetype="pdf"
            ) as document:

                for page_number, page in enumerate(document, start=1):

                    text = page.get_text("text")

                    pages.append({
                        "page_number": page_number,
                        "text": text.strip()
                    })

        except Exception as exc:
            raise ValueError(f"PDF extraction failed: {exc}") from exc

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
