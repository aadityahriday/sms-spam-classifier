import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string
from src.logger import get_logger

logger = get_logger(__name__)

class TextPreprocessor:
    """Handles NLP text preprocessing: lowercasing, tokenization, stemming."""
    
    def __init__(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            logger.info("Downloading NLTK stopwords and punkt...")
            nltk.download('stopwords')
            nltk.download('punkt')
            self.stop_words = set(stopwords.words('english'))
            
        self.stemmer = PorterStemmer()

    def preprocess(self, text: str) -> str:
        """
        Cleans the input text by applying standard NLP techniques.
        """
        if not isinstance(text, str):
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
