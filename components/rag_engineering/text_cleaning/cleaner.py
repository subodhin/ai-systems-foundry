import re
import unicodedata


class TextCleaner:

    def clean(self, text: str) -> str:
        """Clean extracted PDF text while preserving document structure."""

        if not text:
            return ""

        # 1. Normalize Unicode characters
        text = unicodedata.normalize("NFKC", text)

        # 2. Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 3. Remove zero-width and unwanted control characters
        text = "".join(
            char for char in text
            if unicodedata.category(char) != "Cf"
            or char == "\n"
        )

        text = "".join(
            char for char in text
            if char in "\n\t" or not unicodedata.category(char).startswith("C")
        )

        # 4. Replace non-breaking spaces
        text = text.replace("\u00A0", " ")

        # 5. Fix words split across lines by hyphenation
        text = re.sub(
            r"(?<=[a-zA-Z])-\s*\n\s*(?=[a-zA-Z])",
            "",
            text
        )

        # 6. Normalize spaces and tabs
        text = re.sub(r"[ \t]+", " ", text)

        # 7. Remove spaces around line breaks
        text = re.sub(r" *\n *", "\n", text)

        # 8. Normalize excessive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)

        # 9. Remove leading and trailing whitespace
        return text.strip()