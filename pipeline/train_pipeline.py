import os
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
