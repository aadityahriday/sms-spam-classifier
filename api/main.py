"""
FastAPI application for SMS Spam Classification.
Provides a REST API with health check and prediction endpoints.
"""
import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pipeline.inference_pipeline import InferenceEngine
from src.logger import get_logger

logger = get_logger(__name__)

# ── Globals ────────────────────────────────────────────────
engine: InferenceEngine | None = None


# ── Lifespan (replaces deprecated on_event) ────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model on startup; clean up on shutdown."""
    global engine
    model_path = os.path.join(PROJECT_ROOT, "models", "model.pkl")
    vectorizer_path = os.path.join(PROJECT_ROOT, "models", "vectorizer.pkl")
    try:
        engine = InferenceEngine(model_path, vectorizer_path)
        logger.info("API initialized — model loaded.")
    except FileNotFoundError:
        logger.warning(
            "Model artifacts not found on startup. "
            "Run the training pipeline first: python pipeline/train_pipeline.py"
        )
    yield  # app is running
    engine = None
    logger.info("API shutdown — resources released.")


# ── FastAPI app ────────────────────────────────────────────
app = FastAPI(
    title="SMS Spam Classifier API",
    description="A production-grade REST API for classifying SMS messages as Spam or Ham.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Schemas ────────────────────────────────────────────────
class PredictionRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    text: str
    prediction: str
    confidence: float


# ── Endpoints ──────────────────────────────────────────────
@app.get("/")
def health_check():
    """Health-check endpoint."""
    return {
        "status": "healthy",
        "service": "SMS Spam Classifier",
        "model_loaded": engine is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Classify an SMS message as spam or ham."""
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Train the pipeline first: python pipeline/train_pipeline.py",
        )

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        result = engine.predict(request.text)
        return result
    except Exception as e:
        logger.error(f"API Error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during prediction.")
