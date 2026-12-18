"""Tests for recursive character-based page chunking."""

import pytest

from components.rag_engineering.chunking import TextChunker


def test_empty_input_produces_no_chunks():
    assert TextChunker().chunk_pages([], "doc-1") == []


def test_single_short_page_is_one_chunk():
    chunks = TextChunker().chunk_pages(
        [{"page_number": 1, "text": "A short page."}], "doc-1"
    )

    assert len(chunks) == 1
    assert chunks[0]["text"] == "A short page."
    assert chunks[0]["start_char"] == 0
    assert chunks[0]["end_char"] == len("A short page.")


def test_long_text_is_split_within_configured_size():
    text = "word " * 30
    chunks = TextChunker(chunk_size=20, chunk_overlap=4).chunk_pages(
        [{"page_number": 1, "text": text}], "doc-1"
    )

    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= 20 for chunk in chunks)


def test_overlap_repeats_source_text_between_chunks():
    text = "abcdefghij klmnopqrst uvwxyz"
    chunks = TextChunker(chunk_size=12, chunk_overlap=4).chunk_pages(
        [{"page_number": 1, "text": text}], "doc-1"
    )

    assert len(chunks) > 1
    for previous, current in zip(chunks, chunks[1:]):
        assert current["start_char"] < previous["end_char"]
        assert text[current["start_char"]:previous["end_char"]] == previous["text"][
            current["start_char"] - previous["start_char"]:
        ]


def test_multiple_pages_are_independent_and_preserve_order():
    pages = [
        {"page_number": 4, "text": "first page text", "extraction_method": "native"},
        {"page_number": 5, "text": "second page text", "extraction_method": "ocr"},
    ]
    chunks = TextChunker(chunk_size=8, chunk_overlap=2).chunk_pages(pages, "doc-x")

    assert [chunk["page_number"] for chunk in chunks] == [4] * 3 + [5] * 3
    assert [chunk["chunk_index"] for chunk in chunks] == [0, 1, 2, 0, 1, 2]
    assert [chunk["extraction_method"] for chunk in chunks] == ["native"] * 3 + ["ocr"] * 3
    assert all(chunk["document_id"] == "doc-x" for chunk in chunks)


def test_offsets_point_to_exact_source_substrings():
    text = "Heading\n\nA sentence. Another sentence follows."
    chunks = TextChunker(chunk_size=18, chunk_overlap=3).chunk_pages(
        [{"page_number": 2, "text": text}], "doc-1"
    )

    for chunk in chunks:
        assert chunk["text"] == text[chunk["start_char"]:chunk["end_char"]]


def test_chunks_cover_every_source_character():
    text = "A long text with\nparagraph breaks and punctuation!" * 5
    chunks = TextChunker(chunk_size=17, chunk_overlap=3).chunk_pages(
        [{"page_number": 1, "text": text}], "doc-1"
    )
    covered = set()
    for chunk in chunks:
        covered.update(range(chunk["start_char"], chunk["end_char"]))

    assert covered == set(range(len(text)))


@pytest.mark.parametrize("chunk_size", [0, -1, 1.5, True])
def test_invalid_chunk_size_raises(chunk_size):
    with pytest.raises(ValueError, match="chunk_size"):
        TextChunker(chunk_size=chunk_size, chunk_overlap=0)


@pytest.mark.parametrize("overlap", [-1, 10, 1.5, True])
def test_invalid_overlap_raises(overlap):
    with pytest.raises(ValueError, match="chunk_overlap"):
        TextChunker(chunk_size=10, chunk_overlap=overlap)


def test_unicode_text_and_offsets_are_preserved():
    text = "Καλημέρα 🌍 你好 — café"
    chunks = TextChunker(chunk_size=8, chunk_overlap=2).chunk_pages(
        [{"page_number": 1, "text": text}], "unicode-doc"
    )

    assert "".join(chunk["text"] for chunk in chunks) != ""  # Chunks retain Unicode content.
    assert all(chunk["text"] == text[chunk["start_char"]:chunk["end_char"]] for chunk in chunks)
    assert "🌍" in "".join(chunk["text"] for chunk in chunks)


def test_empty_page_is_skipped_without_losing_following_page():
    chunks = TextChunker().chunk_pages(
        [
            {"page_number": 1, "text": ""},
            {"page_number": 2, "text": "content"},
        ],
        "doc-1",
    )

    assert len(chunks) == 1
    assert chunks[0]["page_number"] == 2


def test_boundary_conditions_and_metadata_defaults():
    chunks = TextChunker(chunk_size=5, chunk_overlap=0).chunk_pages(
        [{"text": "12345"}], "doc-1"
    )

    assert len(chunks) == 1
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["page_number"] == 1
    assert chunks[0]["extraction_method"] == "unknown"
    assert chunks[0]["text"] == "12345"
