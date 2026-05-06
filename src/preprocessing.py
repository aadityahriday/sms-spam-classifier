"""
Text preprocessing module for NLP pipeline.
Handles lowercasing, tokenization, stopword removal, and stemming.
"""
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string
from src.logger import get_logger

logger = get_logger(__name__)

# Download all required NLTK data upfront at module load
_NLTK_RESOURCES = ['stopwords', 'punkt', 'punkt_tab']
for _res in _NLTK_RESOURCES:
    try:
        nltk.data.find(f'tokenizers/{_res}' if _res.startswith('punkt') else f'corpora/{_res}')
    except LookupError:
        logger.info(f"Downloading NLTK resource: {_res}")
        nltk.download(_res, quiet=True)


class TextPreprocessor:
    """Handles NLP text preprocessing: lowercasing, tokenization, stemming."""

    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()

    def preprocess(self, text: str) -> str:
        """
        Cleans the input text by applying standard NLP techniques.
        
        Args:
            text: Raw input string.

        Returns:
            Cleaned and stemmed text string.
        """
        if not isinstance(text, str) or not text.strip():
            return ""

        # Convert to lowercase
        text = text.lower()

        # Tokenize
        tokens = nltk.word_tokenize(text)

        # Remove special characters and stopwords, and apply stemming
        processed_tokens = [
            self.stemmer.stem(t) for t in tokens
            if t.isalnum() and t not in self.stop_words and t not in string.punctuation
        ]

        return " ".join(processed_tokens)
