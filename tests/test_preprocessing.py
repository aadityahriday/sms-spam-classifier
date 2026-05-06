"""Unit tests for the TextPreprocessor module."""
import sys
import os
import pytest

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import TextPreprocessor


@pytest.fixture
def preprocessor():
    return TextPreprocessor()


# ── Core behaviour tests ──────────────────────────────────────

def test_lowercasing(preprocessor):
    """Uppercase tokens should be lowercased before stemming."""
    processed = preprocessor.preprocess("RUNNING FAST")
    # "running" → stemmed to "run"; "fast" is not a stopword
    assert "run" in processed
    assert "fast" in processed


def test_punctuation_removal(preprocessor):
    """Punctuation and special characters should be stripped."""
    processed = preprocessor.preprocess("Hello! Win $1000 now!!!")
    assert "!" not in processed
    assert "$" not in processed


def test_stopwords_removal(preprocessor):
    """Common English stopwords must be removed."""
    processed = preprocessor.preprocess("This is a simple test")
    # "this", "is", "a" are stopwords → removed
    assert "this" not in processed
    assert "is" not in processed
    # "simple" and "test" survive (stemmed)
    assert "simpl" in processed
    assert "test" in processed


def test_stemming(preprocessor):
    """PorterStemmer should reduce words to their root form."""
    processed = preprocessor.preprocess("running runs")
    tokens = processed.split()
    # "running" → "run", "runs" → "run"
    assert all(t == "run" for t in tokens), f"Expected all 'run', got {tokens}"


def test_empty_input(preprocessor):
    """Empty or whitespace-only input should return an empty string."""
    assert preprocessor.preprocess("") == ""
    assert preprocessor.preprocess("   ") == ""


def test_non_string_input(preprocessor):
    """Non-string input should return an empty string without raising."""
    assert preprocessor.preprocess(None) == ""
    assert preprocessor.preprocess(123) == ""


def test_numeric_tokens_kept(preprocessor):
    """Purely numeric tokens should survive preprocessing."""
    processed = preprocessor.preprocess("Call 999 or text 12345")
    assert "999" in processed
    assert "12345" in processed
