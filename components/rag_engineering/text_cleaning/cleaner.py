import logging
import re
import unicodedata

logger = logging.getLogger(__name__)


class TextCleaner:
    """Normalize extracted text while keeping its document structure."""

    def clean(self, text: str) -> str:
        """Clean extracted PDF or OCR text without flattening its paragraphs."""
        if text is None or text == "":
            logger.debug("Skipping empty text cleanup")
            return ""
        if not isinstance(text, str):
            raise TypeError("Text to clean must be a string or None.")

        original_length = len(text)
        text = unicodedata.normalize("NFKC", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = text.replace("\u00a0", " ")

        # Drop nonprinting controls, but keep line structure and joiners used
        # by some scripts and emoji. Newlines and tabs are normalized below.
        text = "".join(
            char for char in text
            if char in "\n\t\u200c\u200d"
            or not unicodedata.category(char).startswith("C")
        )

        # Join alphabetic words split by a line-end hyphen. Restrict this to
        # one physical line break so paragraph breaks and spaced dashes stay.
        text = re.sub(r"(?<=[^\W\d_])-[ \t]*\n[ \t]*(?=[^\W\d_])", "", text)

        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text.strip()

        logger.debug("Cleaned extracted text (%d to %d characters)", original_length, len(text))
        return text
