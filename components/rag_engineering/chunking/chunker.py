"""Recursive character-based chunking for page-oriented documents."""

import re
from typing import Any, Dict, List, Sequence, Tuple


class TextChunker:
    """Split page text at increasingly fine boundaries while tracking offsets.

    Chunk offsets are zero-based, half-open positions in the supplied page
    text. Pages are chunked independently and retain their input order.
    """

    DEFAULT_CHUNK_SIZE = 1000
    DEFAULT_CHUNK_OVERLAP = 150

    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE,
                 chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
        self._validate_configuration(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def _validate_configuration(chunk_size: int, chunk_overlap: int) -> None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int) or chunk_overlap < 0:
            raise ValueError("chunk_overlap must be a non-negative integer")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

    @staticmethod
    def _preferred_boundary(text: str, start: int, limit: int) -> int:
        """Return the latest boundary from the highest-priority available tier."""
        window = text[start:limit]
        # A boundary is placed after the separator so the source remains an
        # exact concatenation of covered spans, including its whitespace.
        for separator in ("\n\n", "\n"):
            position = window.rfind(separator)
            if position >= 0:
                return start + position + len(separator)

        sentence_matches = list(re.finditer(r"(?<=[.!?])\s+", window))
        if sentence_matches:
            return start + sentence_matches[-1].end()

        position = window.rfind(" ")
        if position >= 0:
            return start + position + 1
        return limit

    def _ranges(self, text: str) -> List[Tuple[int, int]]:
        ranges = []
        start = 0
        text_length = len(text)
        while start < text_length:
            limit = min(start + self.chunk_size, text_length)
            end = limit if limit == text_length else self._preferred_boundary(text, start, limit)
            if end <= start:
                end = limit  # Character-level fallback for an unsplittable span.
            ranges.append((start, end))
            if end == text_length:
                break
            start = max(start + 1, end - self.chunk_overlap)
        return ranges

    def chunk_pages(self, pages: Sequence[Dict[str, Any]], document_id: str) -> List[Dict[str, Any]]:
        """Chunk extracted pages and attach source, extraction and offset metadata."""
        chunks = []
        for page_index, page in enumerate(pages, start=1):
            page_text = page.get("text", "") or ""
            if not isinstance(page_text, str):
                raise TypeError("Each page's text must be a string")
            page_number = page.get("page_number", page_index)
            extraction_method = page.get("extraction_method", "unknown")
            for chunk_index, (start, end) in enumerate(self._ranges(page_text)):
                chunks.append({
                    "document_id": document_id,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "start_char": start,
                    "end_char": end,
                    "extraction_method": extraction_method,
                    "text": page_text[start:end],
                })
        return chunks
