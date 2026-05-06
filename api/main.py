from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.inference_pipeline import InferenceEngine
from src.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="SMS Spam Classifier API",
    description="A production-grade REST API for classifying SMS messages as Spam or Ham.",
    version="1.0.0"
)

class PredictionRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    text: str
    prediction: str
    confidence: float

engine = None

@app.on_event("startup")
def load_model():
    global engine
    try:
        engine = InferenceEngine("models/model.pkl", "models/vectorizer.pkl")
        logger.info("API initialized with model loaded.")
    except Exception as e:
        logger.warning("Models not found on startup. API will return 500 until trained.")

@app.get("/")
def health_check():
    return {"status": "healthy", "service": "SMS Spam Classifier"}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if not engine:
        raise HTTPException(status_code=500, detail="Model is not initialized. Please train the pipeline first.")
    
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
        
    try:
        result = engine.predict(request.text)
        return result
    except Exception as e:
        logger.error(f"API Error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during prediction.")
