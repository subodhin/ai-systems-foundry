"""Tests for extracted text normalization."""

import pytest

from components.rag_engineering.text_cleaning.cleaner import TextCleaner


@pytest.fixture
def cleaner():
    return TextCleaner()


@pytest.mark.parametrize("text", ["", None])
def test_empty_input_returns_empty_string(cleaner, text):
    assert cleaner.clean(text) == ""


def test_non_string_input_is_rejected(cleaner):
    with pytest.raises(TypeError, match="must be a string"):
        cleaner.clean(["not", "text"])


def test_whitespace_only_input_returns_empty_string(cleaner):
    assert cleaner.clean(" \t\n\r\u00a0 ") == ""


def test_normalizes_line_endings(cleaner):
    assert cleaner.clean("First\r\nSecond\rThird") == "First\nSecond\nThird"


def test_normalizes_unicode_and_keeps_meaningful_characters(cleaner):
    assert cleaner.clean("Cafe\u0301\u00a0\uff21\u200b👩\u200d💻") == "Café A👩\u200d💻"


def test_joins_hyphenated_word_at_line_break(cleaner):
    assert cleaner.clean("inter-\nnational") == "international"


def test_hyphenation_supports_unicode_letters(cleaner):
    assert cleaner.clean("über-\nmäßig") == "übermäßig"


def test_preserves_hyphens_that_are_not_line_breaks(cleaner):
    assert cleaner.clean("well-known and long-\n\nterm") == "well-known and long-\n\nterm"


def test_preserves_paragraphs_and_headings(cleaner):
    text = "  Heading  \n\nFirst paragraph.\nSecond line.\n\nNext paragraph!  "

    assert cleaner.clean(text) == "Heading\n\nFirst paragraph.\nSecond line.\n\nNext paragraph!"


def test_normalizes_spaces_without_changing_punctuation(cleaner):
    assert cleaner.clean("A   normal\ttext, with punctuation!  ") == "A normal text, with punctuation!"
