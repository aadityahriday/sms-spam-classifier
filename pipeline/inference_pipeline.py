import pickle
import os
from src.preprocessing import TextPreprocessor
from src.logger import get_logger

logger = get_logger(__name__)

class InferenceEngine:
    """Handles loading the trained model and making real-time predictions."""
    
    def __init__(self, model_path: str, vectorizer_path: str):
        if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
            raise FileNotFoundError("Model or Vectorizer artifacts not found. Please train the model first.")
            
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(vectorizer_path, "rb") as f:
            self.vectorizer = pickle.load(f)
            
        self.preprocessor = TextPreprocessor()
        logger.info("Inference Engine initialized successfully.")

    def predict(self, text: str) -> dict:
        """
        Predicts whether a given text is spam or ham.
        """
        try:
            processed_text = self.preprocessor.preprocess(text)
            vectorized_text = self.vectorizer.transform([processed_text]).toarray()
            
            prediction_idx = self.model.predict(vectorized_text)[0]
            confidence = self.model.predict_proba(vectorized_text)[0].max()
            
            label = "SPAM" if prediction_idx == 1 else "HAM"
            
            logger.info(f"Prediction made: {label} (Conf: {confidence:.2f})")
            
            return {
                "text": text,
                "prediction": label,
                "confidence": float(confidence)
            }
        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            raise e
