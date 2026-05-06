"""
Inference pipeline for SMS Spam Classifier.
Loads trained model artifacts and provides real-time predictions.
"""
import pickle
import os
import sys

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import TextPreprocessor
from src.logger import get_logger

logger = get_logger(__name__)


class InferenceEngine:
    """Handles loading the trained model and making real-time predictions."""

    def __init__(self, model_path: str, vectorizer_path: str):
        """
        Initialize the inference engine with serialized artifacts.

        Args:
            model_path: Absolute or relative path to the pickled model.
            vectorizer_path: Absolute or relative path to the pickled vectorizer.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model artifact not found at: {model_path}")
        if not os.path.exists(vectorizer_path):
            raise FileNotFoundError(f"Vectorizer artifact not found at: {vectorizer_path}")

        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(vectorizer_path, "rb") as f:
            self.vectorizer = pickle.load(f)

        self.preprocessor = TextPreprocessor()
        logger.info("Inference Engine initialized successfully.")

    def predict(self, text: str) -> dict:
        """
        Predict whether a given text is spam or ham.

        Args:
            text: Raw SMS text to classify.

        Returns:
            Dictionary with keys: text, prediction, confidence.
        """
        if not isinstance(text, str) or not text.strip():
            return {"text": text, "prediction": "UNKNOWN", "confidence": 0.0}

        try:
            processed_text = self.preprocessor.preprocess(text)
            vectorized_text = self.vectorizer.transform([processed_text])

            prediction_idx = self.model.predict(vectorized_text)[0]

            # Not all models support predict_proba (e.g. some SVM kernels)
            if hasattr(self.model, 'predict_proba'):
                confidence = float(self.model.predict_proba(vectorized_text)[0].max())
            else:
                confidence = 1.0

            label = "SPAM" if prediction_idx == 1 else "HAM"

            logger.info(f"Prediction: {label} (confidence={confidence:.2f})")

            return {
                "text": text,
                "prediction": label,
                "confidence": confidence,
            }
        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            raise
