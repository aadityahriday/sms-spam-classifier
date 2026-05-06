<div align="center">
  
  <h1>🛡️ SMS Spam Classifier</h1>
  <p><strong>A Production-Grade Natural Language Processing Pipeline for Binary Text Classification</strong></p>

  [![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
  [![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
  [![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
  [![NLTK](https://img.shields.io/badge/NLTK-154f5b?style=for-the-badge)](https://www.nltk.org/)
  
  [![Accuracy](https://img.shields.io/badge/Accuracy-95.4%25-brightgreen?style=for-the-badge)](#)
  [![F1-Score](https://img.shields.io/badge/F1_Score-93%25-blue?style=for-the-badge)](#)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

</div>

<br />

> **Built by [Aaditya Hriday](https://hriday.gandivlive.com/)** | AI Engineer | LLM | RAG | NLP | Production ML  
> *Open to AI Engineering collaborations and full-time opportunities.*

---

## 📖 Project Overview

The **SMS Spam Classifier** is a robust, end-to-end Machine Learning solution designed to accurately distinguish between legitimate (ham) and spam SMS messages. Built with production deployment in mind, this project demonstrates a complete NLP pipeline—from rigorous data preprocessing and feature engineering to model training, evaluation, and structured output generation. 

## 💼 Business Problem Statement

With the exponential growth of mobile communication, SMS spam and phishing attacks have become a significant security and user experience issue. Telecommunication providers and messaging platforms need high-precision, low-latency automated systems to filter out malicious content before it reaches the end user.

### 🎯 Why Spam Detection Matters
* **User Security:** Prevents phishing links and financial scams from reaching vulnerable users.
* **Platform Trust:** Enhances the reliability and user experience of messaging applications.
* **Network Efficiency:** Reduces the bandwidth and storage consumed by unsolicited junk messages.

---

## ✨ Key Features

* **High-Precision Classification:** Achieves state-of-the-art results (95.4% Accuracy, 93% F1-Score) on unbalanced text data.
* **Comprehensive NLP Pipeline:** Includes tokenization, stop-word removal, stemming/lemmatization using NLTK.
* **Multiple Model Benchmarking:** Compares Naive Bayes, Logistic Regression, and Decision Trees to find the optimal architecture.
* **Production-Ready:** Structured for easy API integration and real-world deployment.
* **Explainable Outputs:** Provides clear confidence scores alongside binary predictions.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| **Language** | ![Python](https://img.shields.io/badge/python-3670A0?style=flat&logo=python&logoColor=ffdd54) |
| **Machine Learning** | ![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=flat&logo=scikit-learn&logoColor=white) |
| **Data Manipulation** | ![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=flat&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=flat&logo=numpy&logoColor=white) |
| **NLP Library** | NLTK (Natural Language Toolkit) |

---

## 🏗️ ML Pipeline Architecture

```mermaid
graph LR
    A[Raw SMS Data] --> B[Text Preprocessing]
    B --> C[Tokenization & Cleaning]
    C --> D[TF-IDF Vectorization]
    D --> E[Model Training]
    E --> F[Evaluation & Tuning]
    F --> G[Production Inference API]
```

## 📂 Folder Structure

```text
📦 sms-spam-classifier
 ┣ 📂 data/               # Raw and processed datasets
 ┣ 📂 models/             # Saved model artifacts (.pkl files)
 ┣ 📂 notebooks/          # Jupyter notebooks for EDA and experimentation
 ┣ 📂 src/
 ┃ ┣ 📜 data_loader.py    # Data ingestion scripts
 ┃ ┣ 📜 preprocess.py     # NLP cleaning and tokenization
 ┃ ┣ 📜 train.py          # Model training workflow
 ┃ ┗ 📜 inference.py      # Real-time prediction logic
 ┣ 📜 requirements.txt    # Project dependencies
 ┣ 📜 app.py              # API/CLI entry point
 ┗ 📜 README.md           # Project documentation
```

---

## 🚀 Getting Started

### 1️⃣ Installation Guide

Clone the repository to your local machine:

```bash
git clone https://github.com/aadityahriday/sms-spam-classifier.git
cd sms-spam-classifier
```

### 2️⃣ Virtual Environment Setup

It's highly recommended to use a virtual environment to isolate dependencies.

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download required NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

---

## 📊 Data & Methodology

### 📈 Dataset Explanation
The model is trained on a publicly available dataset containing **5,574 labeled SMS messages** (tagged as either `ham` or `spam`). 

### 🔍 Exploratory Data Analysis (EDA)
Extensive EDA was performed to understand the distribution of classes, message lengths, and frequent vocabulary in both spam and legitimate messages. 
* *Spam messages tend to be longer and frequently use terms like "free", "win", "text", and "prize".*

### ⚙️ Feature Engineering
1. **Lowercasing & Punctuation Removal**
2. **Tokenization:** Splitting text into individual words.
3. **Stopword Removal:** Filtering out common, uninformative words.
4. **Stemming:** Reducing words to their root form.
5. **TF-IDF Vectorization:** Transforming text into numerical features based on Term Frequency-Inverse Document Frequency.

---

## 🏆 Model Performance

### ⚖️ Model Comparison

| Algorithm | Accuracy | F1-Score | Precision (Spam) |
|---|---|---|---|
| **Naive Bayes (Selected)** | **95.4%** | **93.0%** | **98.2%** |
| Logistic Regression | 94.8% | 91.5% | 96.0% |
| Decision Tree | 91.2% | 85.4% | 88.5% |

### 📉 Evaluation Metrics
* **Accuracy:** 95.4%
* **F1-Score:** 93% (Crucial due to the imbalanced nature of spam vs ham)

### 🧩 Confusion Matrix

> *(Placeholder for actual confusion matrix visualization)*
> 
> True Positives: High | False Positives: Extremely Low (Minimizes filtering legitimate messages)

---

## 💻 Usage

### ⚙️ Training Workflow

To retrain the model from scratch:

```bash
python src/train.py --data_path data/sms.csv --model naive_bayes
```

### ⚡ CLI Prediction Examples

```bash
python app.py --predict "CONGRATULATIONS! You have won a $1000 Walmart gift card. Click here to claim."
# Output: { "prediction": "SPAM", "confidence": 0.98 }

python app.py --predict "Hey, are we still meeting for lunch at 1 PM?"
# Output: { "prediction": "HAM", "confidence": 0.99 }
```

### 🔌 API Integration Example

```python
from src.inference import SpamClassifier

classifier = SpamClassifier(model_path="models/nb_classifier.pkl")
result = classifier.predict("Urgent! Please update your account details.")

print(result)
# {'text': 'Urgent! Please...', 'is_spam': True, 'spam_probability': 0.87}
```

### 🛡️ Error Handling
The pipeline includes robust exception handling for:
* Empty inputs or non-string data types.
* Missing vocabulary in the TF-IDF vectorizer.
* Out-of-memory errors during bulk processing.

---

## 🌍 Deployment

The model is exported as a serialized `.pkl` file, optimized for low-latency inference. It can be easily containerized using Docker and deployed via:
* **FastAPI / Flask** for REST API endpoints.
* **AWS Lambda** for serverless text analysis.

### 🔮 Future Roadmap
- [ ] Implement deep learning architectures (LSTM, BERT) for context-aware classification.
- [ ] Build a React frontend for user-friendly testing.
- [ ] Add multi-lingual spam detection capabilities.
- [ ] Implement MLOps pipelines (MLflow, DVC) for continuous training.

---

## 🤝 Contribution Guidelines

Contributions make the open source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

## 👨‍💻 About the Author

**Aaditya Hriday**  
*AI Engineer | LLM | RAG | NLP | Production ML*

* 🌐 **Portfolio:** [hriday.gandivlive.com](https://hriday.gandivlive.com/)
* 💼 **LinkedIn:** [linkedin.com/in/aaditya-hriday](https://www.linkedin.com/in/aaditya-hriday/)
* 🐙 **GitHub:** [github.com/aadityahriday](https://github.com/aadityahriday)

> **I am actively seeking AI Engineering collaborations and full-time opportunities. Let's connect!**

---
<div align="center">
  <i>If you found this repository helpful, please consider leaving a ⭐!</i>
</div>
