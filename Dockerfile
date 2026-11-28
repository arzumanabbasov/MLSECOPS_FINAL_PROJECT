FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    MLFLOW_TRACKING_URI=http://mlflow:5000 \
    LOGS_DIR=/app/logs

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code. Data, logs and artifacts are mounted as volumes.
COPY src/ ./src/
COPY streamlit_app/ ./streamlit_app/
COPY scripts/ ./scripts/

RUN mkdir -p artifacts logs reports data/raw

EXPOSE 8000 8501

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
