import pytest
from src.preprocessing import TextPreprocessor

@pytest.fixture
def preprocessor():
    return TextPreprocessor()

def test_preprocessing_lowercasing(preprocessor):
    text = "HELLO World"
    processed = preprocessor.preprocess(text)
    assert "hello" in processed
    assert "world" in processed

def test_preprocessing_punctuation_removal(preprocessor):
    text = "Hello! Win $1000 now!!!"
    processed = preprocessor.preprocess(text)
    assert "!" not in processed
    assert "$" not in processed

def test_preprocessing_stopwords_removal(preprocessor):
    text = "This is a test of the stopwords"
    processed = preprocessor.preprocess(text)
    assert "this" not in processed
    assert "is" not in processed
    assert "test" in processed

def test_preprocessing_stemming(preprocessor):
    text = "running runner runs"
    processed = preprocessor.preprocess(text)
    # Stemmer reduces running, runner, runs to something like 'run' or 'runner'
    assert "run" in processed
