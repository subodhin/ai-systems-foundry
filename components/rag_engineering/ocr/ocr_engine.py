"""Local OCR backed by Tesseract."""

import logging
import time
from io import BytesIO
from typing import Union

import pytesseract
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)


class OCREngine:
    """Extract text from a Pillow image or encoded image bytes."""

    def extract_text(self, image: Union[Image.Image, bytes, bytearray]) -> str:
        started = time.perf_counter()
        try:
            if isinstance(image, (bytes, bytearray)):
                with Image.open(BytesIO(image)) as opened_image:
                    text = pytesseract.image_to_string(opened_image)
            elif isinstance(image, Image.Image):
                text = pytesseract.image_to_string(image)
            else:
                raise TypeError("OCR input must be a Pillow image or encoded image bytes.")

            text = text.strip()
            logger.info(
                "OCR processing completed in %.3f seconds (text detected: %s)",
                time.perf_counter() - started,
                bool(text),
            )
            return text
        except (pytesseract.TesseractError, pytesseract.TesseractNotFoundError,
                UnidentifiedImageError, OSError, TypeError) as exc:
            logger.warning("OCR processing failed: %s", exc)
            logger.info("OCR processing completed in %.3f seconds", time.perf_counter() - started)
            return ""
        except Exception:
            logger.exception("Unexpected OCR processing failure")
            logger.info("OCR processing completed in %.3f seconds", time.perf_counter() - started)
            return ""
