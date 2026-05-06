FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Download ALL required NLTK data (punkt_tab is needed by newer NLTK versions)
RUN python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"

# Copy the rest of the application code
COPY . .

# Expose port for FastAPI
EXPOSE 8000

# Set PYTHONPATH so src/pipeline imports resolve
ENV PYTHONPATH=/app

# Command to run the application
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
