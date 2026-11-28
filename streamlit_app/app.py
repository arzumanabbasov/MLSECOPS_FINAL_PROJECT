"""Streamlit dashboard for House Prices ML monitoring."""

import json
import logging
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

logger = logging.getLogger(__name__)

API_URL: str = os.getenv("API_URL", "http://api:8000")
PREDICTION_LOG_PATH: str = os.getenv(
    "PREDICTION_LOG_PATH", "logs/predictions.csv"
)
REFERENCE_DATA_PATH: str = os.getenv(
    "REFERENCE_DATA_PATH", "data/raw/train.csv"
)
REPORT_OUTPUT_DIR: str = "reports"


st.set_page_config(
    page_title="House Prices ML Dashboard",
    page_icon="🏠",
    layout="wide",
)

st.title("🏠 House Prices ML Dashboard")
st.markdown(
    "Monitor model health, data drift, and make predictions."
)


# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["📊 Model Health", "🔮 Predict", "📈 Drift Report", "🧪 Train Model"],
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def check_api_health() -> dict:  # type: ignore[type-arg]
    """Call the /health endpoint and return the JSON response."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        return resp.json()
    except Exception as exc:
        return {"status": "unreachable", "error": str(exc), "model_loaded": False}


def load_prediction_log() -> pd.DataFrame:
    """Load predictions from the log CSV."""
    path = Path(PREDICTION_LOG_PATH)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(str(path))
    return df


def load_reference_data() -> pd.DataFrame:
    """Load the raw training (reference) dataset."""
    path = Path(REFERENCE_DATA_PATH)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(str(path))


# ── Pages ─────────────────────────────────────────────────────────────────────

if page == "📊 Model Health":
    st.header("Model Health")

    health = check_api_health()
    col1, col2, col3 = st.columns(3)

    with col1:
        status_color = "🟢" if health.get("status") == "ok" else "🔴"
        st.metric("API Status", f"{status_color} {health.get('status', 'unknown')}")

    with col2:
        model_loaded = health.get("model_loaded", False)
        ml_icon = "✅" if model_loaded else "❌"
        st.metric("Model Loaded", f"{ml_icon} {model_loaded}")

    with col3:
        st.metric("API Version", health.get("version", "N/A"))

    st.divider()

    # Prediction log overview
    st.subheader("Recent Predictions")
    df_log = load_prediction_log()
    if df_log.empty:
        st.info("No predictions logged yet. Use the Predict page to generate some.")
    else:
        st.dataframe(df_log.tail(50), use_container_width=True)
        st.metric("Total Predictions", len(df_log))

        if "predicted_price" in df_log.columns:
            prices = pd.to_numeric(df_log["predicted_price"], errors="coerce")
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Avg Predicted Price", f"${prices.mean():,.0f}")
            col_b.metric("Min Predicted Price", f"${prices.min():,.0f}")
            col_c.metric("Max Predicted Price", f"${prices.max():,.0f}")
            st.line_chart(prices.rename("Predicted Price"))


elif page == "🔮 Predict":
    st.header("Make a Prediction")
    st.markdown("Enter house features below or upload a CSV.")

    upload_tab, manual_tab = st.tabs(["📂 Upload CSV", "✍️ Manual Entry"])

    with upload_tab:
        uploaded = st.file_uploader("Upload test CSV", type=["csv"])
        if uploaded is not None:
            df_up = pd.read_csv(uploaded)
            st.write(f"Loaded {len(df_up)} rows.")
            st.dataframe(df_up.head(5), use_container_width=True)

            if st.button("Predict from CSV"):
                instances = df_up.to_dict(orient="records")
                with st.spinner("Getting predictions..."):
                    try:
                        resp = requests.post(
                            f"{API_URL}/predict",
                            json={"instances": instances},
                            timeout=60,
                        )
                        if resp.status_code == 200:
                            result = resp.json()
                            preds = result["predictions"]
                            df_up["PredictedPrice"] = preds
                            st.success(f"✅ {result['count']} predictions made.")
                            st.dataframe(df_up[["PredictedPrice"]].head(20))
                            st.line_chart(df_up["PredictedPrice"])
                        else:
                            st.error(f"API error {resp.status_code}: {resp.text}")
                    except Exception as exc:
                        st.error(f"Request failed: {exc}")

    with manual_tab:
        st.markdown("Enter a sample house:")
        col1, col2, col3 = st.columns(3)
        with col1:
            gr_liv_area = st.number_input("GrLivArea (sqft)", min_value=100, max_value=10000, value=1710)
            overall_qual = st.slider("Overall Quality", 1, 10, 7)
            year_built = st.number_input("Year Built", min_value=1800, max_value=2024, value=2003)
        with col2:
            garage_cars = st.number_input("Garage Cars", min_value=0, max_value=10, value=2)
            total_bsmt_sf = st.number_input("Total Basement SF", min_value=0, max_value=6000, value=856)
            full_bath = st.number_input("Full Bath", min_value=0, max_value=10, value=2)
        with col3:
            neighborhood = st.selectbox(
                "Neighborhood",
                ["CollgCr", "Veenker", "Crawfor", "NoRidge", "Mitchel",
                 "Somerst", "NWAmes", "OldTown", "BrkSide", "Sawyer"],
            )
            ms_zoning = st.selectbox("MS Zoning", ["RL", "RM", "C (all)", "FV", "RH"])
            yr_sold = st.number_input("Year Sold", min_value=2000, max_value=2030, value=2008)

        if st.button("🔮 Predict Price"):
            instance = {
                "MSZoning": ms_zoning, "LotFrontage": 65.0, "LotArea": 8450,
                "Street": "Pave", "LotShape": "Reg", "LandContour": "Lvl",
                "Utilities": "AllPub", "LotConfig": "Inside", "LandSlope": "Gtl",
                "Neighborhood": neighborhood, "Condition1": "Norm", "Condition2": "Norm",
                "BldgType": "1Fam", "HouseStyle": "2Story",
                "OverallQual": overall_qual, "OverallCond": 5,
                "YearBuilt": year_built, "YearRemodAdd": year_built,
                "RoofStyle": "Gable", "RoofMatl": "CompShg",
                "Exterior1st": "VinylSd", "Exterior2nd": "VinylSd",
                "MasVnrType": "BrkFace", "MasVnrArea": 196.0,
                "ExterQual": "Gd", "ExterCond": "TA", "Foundation": "PConc",
                "BsmtQual": "Gd", "BsmtCond": "TA", "BsmtExposure": "No",
                "BsmtFinType1": "GLQ", "BsmtFinSF1": 706.0,
                "BsmtFinType2": "Unf", "BsmtFinSF2": 0.0,
                "BsmtUnfSF": 150.0, "TotalBsmtSF": float(total_bsmt_sf),
                "Heating": "GasA", "HeatingQC": "Ex", "CentralAir": "Y",
                "Electrical": "SBrkr", "1stFlrSF": 856, "2ndFlrSF": 854,
                "LowQualFinSF": 0, "GrLivArea": gr_liv_area,
                "BsmtFullBath": 1.0, "BsmtHalfBath": 0.0,
                "FullBath": full_bath, "HalfBath": 1,
                "BedroomAbvGr": 3, "KitchenAbvGr": 1, "KitchenQual": "Gd",
                "TotRmsAbvGrd": 8, "Functional": "Typ", "Fireplaces": 0,
                "GarageType": "Attchd", "GarageYrBlt": float(year_built),
                "GarageFinish": "RFn", "GarageCars": float(garage_cars),
                "GarageArea": 548.0, "GarageQual": "TA", "GarageCond": "TA",
                "PavedDrive": "Y", "WoodDeckSF": 0, "OpenPorchSF": 61,
                "EnclosedPorch": 0, "3SsnPorch": 0, "ScreenPorch": 0,
                "PoolArea": 0, "MiscVal": 0, "MoSold": 2,
                "YrSold": yr_sold, "SaleType": "WD", "SaleCondition": "Normal",
            }
            with st.spinner("Getting prediction..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/predict",
                        json={"instances": [instance]},
                        timeout=30,
                    )
                    if resp.status_code == 200:
                        price = resp.json()["predictions"][0]
                        st.success(f"💰 Predicted Sale Price: **${price:,.0f}**")
                    else:
                        st.error(f"API error {resp.status_code}: {resp.text}")
                except Exception as exc:
                    st.error(f"Request failed: {exc}")


elif page == "📈 Drift Report":
    st.header("Data Drift Report (EvidentlyAI)")

    df_ref = load_reference_data()
    df_log = load_prediction_log()

    if df_ref.empty:
        st.warning(
            "Reference data not found at `data/raw/train.csv`. "
            "Please ensure training data is available."
        )
    elif df_log.empty:
        st.warning(
            "No prediction log found. "
            "Make some predictions first on the Predict page."
        )
    else:
        # Parse features from prediction log
        if "input_features" in df_log.columns:
            try:
                features_df = pd.DataFrame(
                    df_log["input_features"].apply(json.loads).tolist()
                )
                current_data = features_df
            except Exception:
                current_data = df_log
        else:
            current_data = df_log

        # Align columns
        common_cols = [
            c for c in df_ref.columns if c in current_data.columns
        ]
        if not common_cols:
            st.error("No common columns between reference and current data.")
        else:
            ref_sample = df_ref[common_cols].dropna().sample(
                min(500, len(df_ref)), random_state=42
            )
            cur_sample = current_data[common_cols].dropna().head(500)

            if st.button("🔄 Generate Drift Report"):
                with st.spinner("Generating EvidentlyAI drift report..."):
                    try:
                        report = Report(metrics=[DataDriftPreset()])
                        report.run(
                            reference_data=ref_sample,
                            current_data=cur_sample,
                        )

                        Path(REPORT_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
                        report_path = f"{REPORT_OUTPUT_DIR}/drift_report.html"
                        report.save_html(report_path)

                        # Display summary
                        report_dict = report.as_dict()
                        metrics = report_dict.get("metrics", [])

                        for m in metrics:
                            result = m.get("result", {})
                            if "dataset_drift" in result:
                                drift_detected = result["dataset_drift"]
                                drift_share = result.get(
                                    "share_of_drifted_columns", 0.0
                                )
                                n_drifted = result.get(
                                    "number_of_drifted_columns", 0
                                )
                                n_total = result.get("number_of_columns", 0)

                                col1, col2, col3 = st.columns(3)
                                col1.metric(
                                    "Drift Detected",
                                    "⚠️ Yes" if drift_detected else "✅ No",
                                )
                                col2.metric(
                                    "Drifted Features",
                                    f"{n_drifted}/{n_total}",
                                )
                                col3.metric(
                                    "Drift Share",
                                    f"{drift_share:.1%}",
                                )
                                break

                        st.success(f"Report saved to `{report_path}`")

                        # Embed HTML report
                        with open(report_path, "r", encoding="utf-8") as f:
                            html_content = f.read()
                        st.components.v1.html(html_content, height=800, scrolling=True)

                    except Exception as exc:
                        st.error(f"Report generation failed: {exc}")


elif page == "🧪 Train Model":
    st.header("Train a New Model")
    st.markdown(
        "Configure hyperparameters and start a new MLflow training run."
    )

    with st.form("train_form"):
        col1, col2 = st.columns(2)
        with col1:
            n_estimators = st.number_input("n_estimators", min_value=10, max_value=5000, value=500)
            learning_rate = st.number_input(
                "learning_rate", min_value=0.001, max_value=1.0,
                value=0.05, step=0.005, format="%.3f"
            )
            max_depth = st.number_input("max_depth", min_value=1, max_value=20, value=4)
        with col2:
            min_samples_leaf = st.number_input("min_samples_leaf", min_value=1, value=15)
            test_size = st.slider("test_size", 0.05, 0.4, 0.2)
            experiment_name = st.text_input("experiment_name", value="house-prices")

        submitted = st.form_submit_button("🚀 Start Training")

    if submitted:
        payload = {
            "data_path": "data/raw/train.csv",
            "n_estimators": int(n_estimators),
            "learning_rate": float(learning_rate),
            "max_depth": int(max_depth),
            "min_samples_leaf": int(min_samples_leaf),
            "test_size": float(test_size),
            "experiment_name": experiment_name,
        }
        with st.spinner("Training in progress... this may take a few minutes."):
            try:
                resp = requests.post(
                    f"{API_URL}/train",
                    json=payload,
                    timeout=600,
                )
                if resp.status_code == 200:
                    result = resp.json()
                    st.success(f"✅ Training complete! Run ID: `{result['run_id']}`")

                    metrics = result.get("metrics", {})
                    cols = st.columns(len(metrics))
                    for col, (k, v) in zip(cols, metrics.items()):
                        col.metric(k.upper(), f"{v:.4f}")

                    st.info(f"Model URI: `{result.get('model_uri')}`")
                else:
                    st.error(f"Training failed ({resp.status_code}): {resp.text}")
            except Exception as exc:
                st.error(f"Request failed: {exc}")
