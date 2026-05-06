import os

files = {
    "requirements.txt": """pandas==2.2.1
numpy==1.26.4
scikit-learn==1.4.1.post1
nltk==3.8.1
fastapi==0.110.0
uvicorn==0.29.0
mlflow==2.11.3
pytest==8.1.1
pyyaml==6.0.1
pydantic==2.6.4
""",
    "Dockerfile": """FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Download required NLTK data
RUN python -m nltk.downloader punkt stopwords

# Copy the rest of the application code
COPY . .

# Expose port for FastAPI
EXPOSE 8000

# Command to run the application
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
""",
    "configs/config.yaml": """data:
  raw_data_path: "data/sms.csv"
  processed_data_path: "artifacts/processed.csv"
model:
  type: "naive_bayes"
  save_path: "models/model.pkl"
  vectorizer_path: "models/vectorizer.pkl"
training:
  test_size: 0.2
  random_state: 42
  max_features: 3000
""",
    "src/__init__.py": "",
    "src/logger.py": """import logging
import os
import sys

def get_logger(name: str) -> logging.Logger:
    \"\"\"Configure and return a logger with standard formatting.\"\"\"
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    if not logger.handlers:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Console Handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # File Handler
        os.makedirs("artifacts", exist_ok=True)
        file_handler = logging.FileHandler("artifacts/app.log")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
    return logger
""",
    "src/data_ingestion.py": """import pandas as pd
import os
from typing import Tuple
from src.logger import get_logger

logger = get_logger(__name__)

class DataIngestion:
    \"\"\"Handles loading and validating the raw dataset.\"\"\"
    
    def __init__(self, data_path: str):
        self.data_path = data_path

    def load_data(self) -> pd.DataFrame:
        \"\"\"
        Loads the dataset from the specified path.
        Returns a DataFrame with 'label' and 'text' columns.
        \"\"\"
        logger.info(f"Loading data from {self.data_path}")
        if not os.path.exists(self.data_path):
            logger.error(f"Data file not found at {self.data_path}")
            raise FileNotFoundError(f"Data file not found at {self.data_path}")
            
        try:
            df = pd.read_csv(self.data_path, encoding='latin-1')
            df = df.iloc[:, :2]
            df.columns = ['label', 'text']
            df['label'] = df['label'].map({'ham': 0, 'spam': 1})
            
            # Drop missing values if any
            df.dropna(inplace=True)
            logger.info(f"Data loaded successfully. Shape: {df.shape}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise e
""",
    "src/preprocessing.py": """import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string
from src.logger import get_logger

logger = get_logger(__name__)

class TextPreprocessor:
    \"\"\"Handles NLP text preprocessing: lowercasing, tokenization, stemming.\"\"\"
    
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
        \"\"\"
        Cleans the input text by applying standard NLP techniques.
        \"\"\"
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
""",
    "pipeline/train_pipeline.py": """import os
import pickle
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import mlflow

from src.data_ingestion import DataIngestion
from src.preprocessing import TextPreprocessor
from src.logger import get_logger

logger = get_logger(__name__)

def load_config():
    with open("configs/config.yaml", "r") as f:
        return yaml.safe_load(f)

def run_training():
    config = load_config()
    
    logger.info("--- Starting Training Pipeline ---")
    
    # Create dummy data if real data is missing
    data_path = config['data']['raw_data_path']
    if not os.path.exists(data_path):
        logger.warning("Data not found, generating dummy data for demonstration.")
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        pd.DataFrame({
            "v1": ["ham", "spam", "ham", "spam", "ham", "spam"], 
            "v2": ["Hey how are you", "URGENT! You have won a 1 week FREE membership", "Are we still on for tonight?", "WINNER!! As a valued network customer you have been selected to receivea Â£900 prize reward!", "I will be late to the meeting", "Text FA to 87121 to receive entry question(std txt rate)T&C's apply"]
        }).to_csv(data_path, index=False)
        
    # 1. Ingestion
    ingestion = DataIngestion(data_path)
    df = ingestion.load_data()
    
    # 2. Preprocessing
    logger.info("Preprocessing text data...")
    preprocessor = TextPreprocessor()
    df['processed_text'] = df['text'].apply(preprocessor.preprocess)
    
    # Save processed data
    os.makedirs(os.path.dirname(config['data']['processed_data_path']), exist_ok=True)
    df.to_csv(config['data']['processed_data_path'], index=False)
    
    # 3. Splitting
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_text'], df['label'], 
        test_size=config['training']['test_size'], 
        random_state=config['training']['random_state']
    )
    
    # 4. Vectorization
    logger.info("Vectorizing text using TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=config['training']['max_features'])
    X_train_vec = vectorizer.fit_transform(X_train).toarray()
    X_test_vec = vectorizer.transform(X_test).toarray()
    
    # 5. Model Training & Comparison
    logger.info("Training models...")
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
    }
    
    best_model = None
    best_f1 = 0
    
    mlflow.set_experiment("SMS_Spam_Classification")
    
    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train_vec, y_train)
            y_pred = model.predict(X_test_vec)
            
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            logger.info(f"Model: {name} | Accuracy: {acc:.4f} | F1: {f1:.4f}")
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("f1_score", f1)
            mlflow.log_param("model_type", name)
            
            if f1 > best_f1:
                best_f1 = f1
                best_model = model
                
    logger.info(f"Best Model selected: {type(best_model).__name__} with F1-Score: {best_f1:.4f}")
    
    # 6. Save Artifacts
    os.makedirs(os.path.dirname(config['model']['save_path']), exist_ok=True)
    with open(config['model']['vectorizer_path'], "wb") as f:
        pickle.dump(vectorizer, f)
    with open(config['model']['save_path'], "wb") as f:
        pickle.dump(best_model, f)
        
    logger.info("Training complete. Artifacts saved.")

if __name__ == "__main__":
    run_training()
""",
    "pipeline/inference_pipeline.py": """import pickle
import os
from src.preprocessing import TextPreprocessor
from src.logger import get_logger

logger = get_logger(__name__)

class InferenceEngine:
    \"\"\"Handles loading the trained model and making real-time predictions.\"\"\"
    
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
        \"\"\"
        Predicts whether a given text is spam or ham.
        \"\"\"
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
""",
    "api/main.py": """from fastapi import FastAPI, HTTPException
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
""",
    "tests/test_preprocessing.py": """import pytest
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
""",
    ".github/workflows/ci.yml": """name: Continuous Integration

on:
  push:
    branches: [ "main" ]
  pull_request:
    branches: [ "main" ]

jobs:
  test:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python 3.11
      uses: actions/setup-python@v4
      with:
        python-version: "3.11"
        
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements.txt
        
    - name: Run Pytest
      run: |
        pytest tests/
"""
}

dirs = ["src", "data", "models", "pipeline", "api", "artifacts", "tests", "configs", ".github", ".github/workflows"]

for d in dirs:
    os.makedirs(d, exist_ok=True)

for filepath, content in files.items():
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

print("Scaffolding completed successfully!")
