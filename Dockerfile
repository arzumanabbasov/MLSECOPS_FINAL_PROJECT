FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
COPY tests/ ./tests/
COPY streamlit_app/ ./streamlit_app/
COPY data/ ./data/
COPY scripts/ ./scripts/

# Create required directories
RUN mkdir -p artifacts mlruns logs reports

ENV PYTHONPATH=/app \
    MLFLOW_TRACKING_URI=http://mlflow:5000 \
    LOGS_DIR=/app/logs

EXPOSE 8000 8501

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
