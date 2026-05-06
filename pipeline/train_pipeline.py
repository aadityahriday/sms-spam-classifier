"""
Training pipeline for SMS Spam Classifier.
Orchestrates data ingestion, preprocessing, vectorization, model training,
comparison, and artifact serialization.
"""
import os
import sys
import pickle
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# Ensure project root is on sys.path so `src.*` imports work
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_ingestion import DataIngestion
from src.preprocessing import TextPreprocessor
from src.logger import get_logger

logger = get_logger(__name__)

CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs", "config.yaml")


def load_config() -> dict:
    """Load YAML configuration from the project configs directory."""
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def _resolve_path(relative_path: str) -> str:
    """Resolve a config-relative path against the project root."""
    return os.path.join(PROJECT_ROOT, relative_path)


def _generate_dummy_data(data_path: str) -> None:
    """Generate a small but realistic dummy dataset for smoke-testing."""
    logger.warning("Data not found, generating dummy data for demonstration.")
    os.makedirs(os.path.dirname(data_path), exist_ok=True)

    ham_messages = [
        "Hey how are you doing today",
        "Are we still on for tonight",
        "I will be late to the meeting sorry",
        "Can you pick up some milk on the way home",
        "Thanks for the birthday wishes everyone",
        "What time is the movie tonight",
        "See you at the gym tomorrow morning",
        "Let me know when you get home safe",
        "Happy anniversary to us darling",
        "Do you want pizza or pasta for dinner",
        "The meeting has been rescheduled to Friday",
        "I just finished reading that book you recommended",
        "Good morning hope you slept well",
        "Can we talk about the project later today",
        "I sent you the files via email",
        "Please remind me to call the doctor tomorrow",
        "Weather looks great for the weekend trip",
        "Sorry I missed your call earlier",
        "The kids are doing well at school this term",
        "Let us plan something for the holidays",
    ]
    spam_messages = [
        "URGENT You have won a 1 week FREE membership call now",
        "WINNER As a valued customer you have been selected for a 900 prize reward",
        "Text FA to 87121 to receive entry question std txt rate applies",
        "Congratulations you have won 1000 cash prize claim now",
        "FREE entry in a weekly competition text WIN to 80085",
        "You have been selected for a special offer call 09061701461",
        "URGENT Your mobile number has won a prize call to claim",
        "Get your free ringtone now text TONE to 12345",
        "You are a winner of 5000 pounds reply to claim your cash prize",
        "Hot singles in your area click here to meet them now",
        "Congratulations your number was selected to receive 500 gift card",
        "WINNER WINNER claim your free trip to Bahamas text YES",
        "Limited time offer buy one get one free call 0800123456",
        "Your account has been compromised click the link to verify",
        "You have won a brand new iPhone collect your prize now",
        "FREE msg Only today apply for a 1000 credit card",
        "Act now and receive a free laptop text LAPTOP to 99999",
        "Special promotion just for you call 09050000555",
        "Double your money guaranteed call our finance team today",
        "Exclusive deal 90 percent off designer watches click here",
    ]

    labels = (["ham"] * len(ham_messages)) + (["spam"] * len(spam_messages))
    texts = ham_messages + spam_messages

    pd.DataFrame({"v1": labels, "v2": texts}).to_csv(data_path, index=False)
    logger.info(f"Dummy data generated with {len(labels)} samples at {data_path}")


def run_training() -> None:
    """Execute the full training pipeline."""
    config = load_config()

    logger.info("=" * 60)
    logger.info("Starting Training Pipeline")
    logger.info("=" * 60)

    # Resolve paths relative to project root
    data_path = _resolve_path(config['data']['raw_data_path'])
    processed_path = _resolve_path(config['data']['processed_data_path'])
    model_path = _resolve_path(config['model']['save_path'])
    vectorizer_path = _resolve_path(config['model']['vectorizer_path'])

    # Create dummy data if real data is missing
    if not os.path.exists(data_path):
        _generate_dummy_data(data_path)

    # ── 1. Ingestion ──────────────────────────────────────────
    ingestion = DataIngestion(data_path)
    df = ingestion.load_data()

    # ── 2. Preprocessing ─────────────────────────────────────
    logger.info("Preprocessing text data...")
    preprocessor = TextPreprocessor()
    df['processed_text'] = df['text'].apply(preprocessor.preprocess)

    # Save processed data
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False)

    # ── 3. Train / Test Split ─────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_text'], df['label'],
        test_size=config['training']['test_size'],
        random_state=config['training']['random_state'],
        stratify=df['label']
    )
    logger.info(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    # ── 4. Vectorization ─────────────────────────────────────
    logger.info("Vectorizing text using TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=config['training']['max_features'])
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # ── 5. Model Training & Comparison ────────────────────────
    logger.info("Training and comparing models...")
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }

    best_model = None
    best_model_name = ""
    best_f1 = -1

    # Optional: use MLflow if available
    try:
        import mlflow
        mlflow.set_experiment("SMS_Spam_Classification")
        use_mlflow = True
    except ImportError:
        use_mlflow = False

    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')

        logger.info(f"  {name:25s} | Accuracy: {acc:.4f} | F1: {f1:.4f}")

        if use_mlflow:
            with mlflow.start_run(run_name=name):
                mlflow.log_param("model_type", name)
                mlflow.log_metric("accuracy", acc)
                mlflow.log_metric("f1_score", f1)

        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name

    logger.info("-" * 60)
    logger.info(f"Best Model: {best_model_name} (F1={best_f1:.4f})")
    logger.info("-" * 60)

    # Print detailed classification report for the best model
    y_best_pred = best_model.predict(X_test_vec)
    logger.info("\n" + classification_report(y_test, y_best_pred, target_names=["Ham", "Spam"]))

    # ── 6. Save Artifacts ─────────────────────────────────────
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)

    logger.info(f"Vectorizer saved to {vectorizer_path}")
    logger.info(f"Model saved to {model_path}")
    logger.info("Training complete.")


if __name__ == "__main__":
    run_training()
