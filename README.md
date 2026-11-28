# House Prices MLSecOps Project

End-to-end MLSecOps pipeline for predicting house sale prices using the
[Kaggle House Prices dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data).

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Getting Started](#getting-started)
4. [Running the System](#running-the-system)
5. [API Endpoints](#api-endpoints)
6. [MLflow Tracking](#mlflow-tracking)
7. [EvidentlyAI Monitoring](#evidentlyai-monitoring)
8. [Streamlit Dashboard](#streamlit-dashboard)
9. [Tests](#tests)
10. [Code Quality](#code-quality)
11. [Git Workflow](#git-workflow)
12. [DVC – Data Version Control](#dvc--data-version-control)
13. [CI/CD Pipeline](#cicd-pipeline)
14. [AI Usage](#ai-usage)
15. [Screenshots](#screenshots)

---

## Project Overview

| Component | Technology |
|---|---|
| ML Model | GradientBoostingRegressor (scikit-learn) |
| Experiment Tracking | MLflow |
| REST API | FastAPI + Uvicorn |
| Containerisation | Docker + Docker Compose |
| Monitoring / Drift | EvidentlyAI |
| Dashboard | Streamlit |
| Data Versioning | DVC |
| CI/CD | GitHub Actions |
| Code Quality | Flake8, Pyright, pytest-cov |

**Target variable:** `SalePrice` (continuous regression)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      docker compose                         │
│                                                             │
│  ┌────────────┐    ┌────────────┐    ┌──────────────────┐  │
│  │  MLflow    │    │  FastAPI   │    │    Streamlit      │  │
│  │  :5000     │◄───│  :8000     │    │    :8501          │  │
│  └────────────┘    └─────┬──────┘    └────────┬─────────┘  │
│       │                  │                    │             │
│  mlruns/           logs/ predictions    reports/            │
│  artifacts/        data/raw/train.csv                       │
└─────────────────────────────────────────────────────────────┘
```

Data flows:

1. Training data (`data/raw/train.csv`) is tracked with DVC.
2. `POST /train` runs preprocessing, trains the model, logs everything to MLflow.
3. `POST /predict` loads the latest MLflow-registered model and returns predictions.
4. Each request + prediction is logged to `logs/predictions.csv`.
5. Streamlit displays the EvidentlyAI drift report generated from the prediction log vs. reference data.

---

## Getting Started

### Prerequisites

- Python 3.11+
- Docker + Docker Compose
- Kaggle account (for the dataset)

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/house-prices-mlsecops.git
cd house-prices-mlsecops
```

### 2. Install Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Download the dataset

**Option A – Kaggle CLI:**

```bash
# Configure Kaggle credentials (~/.kaggle/kaggle.json)
python scripts/download_data.py
```

**Option B – Manual:**

Download `train.csv` and `test.csv` from the
[Kaggle competition page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
and place them in `data/raw/`.

### 4. Track data with DVC (optional but recommended)

```bash
dvc init
dvc add data/raw/train.csv
git add data/raw/train.csv.dvc .gitignore
git commit -m "feat: add training data via DVC"
```

---

## Running the System

### Single command (Docker Compose)

```bash
docker compose up --build
```

This starts:

| Service | URL |
|---|---|
| MLflow UI | http://localhost:5000 |
| REST API (Swagger) | http://localhost:8000/docs |
| Streamlit Dashboard | http://localhost:8501 |

### Local (without Docker)

Start MLflow:

```bash
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:///mlruns/mlflow.db \
  --default-artifact-root artifacts/
```

Start API:

```bash
MLFLOW_TRACKING_URI=http://localhost:5000 uvicorn src.api.app:app --reload
```

Start Streamlit:

```bash
API_URL=http://localhost:8000 streamlit run streamlit_app/app.py
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/train` | Train a new model |
| POST | `/predict` | Predict house prices |
| GET | `/docs` | Swagger UI |

### Train example (Python)

```python
import requests

resp = requests.post("http://localhost:8000/train", json={
    "data_path": "data/raw/train.csv",
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 4,
    "test_size": 0.2,
    "experiment_name": "house-prices"
})
print(resp.json())
```

### Predict example (Python)

```python
import requests

resp = requests.post("http://localhost:8000/predict", json={
    "instances": [{
        "GrLivArea": 1710, "OverallQual": 7,
        "YearBuilt": 2003, "GarageCars": 2.0,
        # ... (see /docs for full schema)
    }]
})
print(f"Predicted price: ${resp.json()['predictions'][0]:,.0f}")
```

---

## MLflow Tracking

Each training run logs:

- **Parameters:** n_estimators, learning_rate, max_depth, etc.
- **Metrics:** RMSE, MAE, R², RMSLE, CV-RMSLE
- **Artifacts:** model, encoders.pkl, scaler.pkl, feature_names.pkl
- **Model Registry:** model automatically registered as `house-prices-model`

Access the MLflow UI at http://localhost:5000.

---

## EvidentlyAI Monitoring

The Streamlit dashboard generates EvidentlyAI reports:

- **Data Drift:** detects distribution shift between training data and incoming predictions.
- **Regression Performance:** tracks prediction quality over time.

Reports are saved as HTML to `reports/`.

---

## Streamlit Dashboard

Accessible at http://localhost:8501, with four pages:

1. **Model Health** – API status, model loaded flag, recent predictions overview.
2. **Predict** – Upload a CSV or enter features manually to get price predictions.
3. **Drift Report** – Generate and view EvidentlyAI drift reports inline.
4. **Train Model** – Trigger a new training run with configurable hyperparameters.

---

## Tests

```bash
# Run all tests with coverage report
pytest tests/ --cov=src --cov-report=term-missing --cov-fail-under=95

# Integration tests (requires running server)
python scripts/test_api.py --url http://localhost:8000
```

Coverage target: **≥ 95%** on all code in `src/`.

---

## Code Quality

```bash
# PEP8 linting (max 1% errors, line-length=120)
flake8 src/ tests/ --max-line-length=120

# Type checking (Pyright strict mode, 0 errors in src/)
pyright src/
```

---

## Git Workflow

- All work happens on **feature branches** (`feat/`, `fix/`, `chore/`)
- Changes reach `main` only via **pull request + merge**
- Minimum **50 commits per person**
- Commit format: `<type>(<scope>): <description>`
  - e.g. `feat(api): add /predict endpoint`
  - e.g. `fix(preprocessing): handle NaN in LotFrontage`

**Pre-commit hooks** (run automatically on `git commit`):

- Flake8 linting
- Pyright type checking
- pytest + coverage (≥ 95%)

Install hooks:

```bash
pip install pre-commit
pre-commit install
```

---

## DVC – Data Version Control

```bash
# Track data
dvc add data/raw/train.csv

# Push to remote (configure remote first)
dvc remote add -d myremote s3://my-bucket/dvc
dvc push

# Pull data on a fresh clone
dvc pull
```

---

## CI/CD Pipeline

GitHub Actions (`.github/workflows/ci.yml`) runs on every push:

1. **Lint** – Flake8 + Pyright
2. **Tests + Coverage** – pytest with ≥ 95% coverage
3. **Docker Build** – builds API and MLflow images, smoke-tests the API container

---

## AI Usage

This project was developed with the assistance of **Kiro AI** (AI-powered IDE):

- Generating the full project scaffold and boilerplate
- Writing preprocessing, model training, and prediction modules
- Creating FastAPI endpoint schemas and logic
- Writing the comprehensive test suite (90+ test cases)
- Setting up GitHub Actions CI/CD pipeline
- Drafting this README

All AI-generated code was reviewed, tested, and adjusted to meet project requirements.

---

## Screenshots

Screenshots of the running system are located in `screenshots/`:

| Screenshot | Description |
|---|---|
| `mlflow_dashboard.png` | MLflow experiment tracking dashboard |
| `api_swagger.png` | REST API Swagger UI |
| `api_predict_postman.png` | Predict endpoint tested via Postman |
| `docker_running.png` | Docker containers in operation |
| `streamlit_dashboard.png` | Streamlit dashboard with drift report |
