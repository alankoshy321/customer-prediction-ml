from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.data_prep import load_scoring_data


st.set_page_config(
    page_title="Customer Purchase Prediction",
    layout="wide",
)


@st.cache_data
def load_metrics():
    if not config.METRICS_PATH.exists():
        return None
    with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_model():
    if not config.BEST_MODEL_PATH.exists():
        return None
    return joblib.load(config.BEST_MODEL_PATH)


def segment_probability(p: float) -> str:
    if p >= 0.7:
        return "High"
    if p >= 0.4:
        return "Medium"
    return "Low"


def show_overview_tab():
    st.title("Customer Purchase Prediction – Will Customer Buy Again?")
    st.markdown(
        "Use this app to understand **which existing customers are likely to buy again**, "
        "compare ML models, and prioritize retention campaigns."
    )

    metrics = load_metrics()
    if metrics is None:
        st.warning("No metrics found. Train models first (`python -m src.train`).")
        return

    st.subheader("Model Comparison (Test Set)")
    best_model = metrics.get("best_model")
    cols = st.columns(4)

    for m in metrics.get("models", []):
        with cols[0 if m["model"] == best_model else 1]:
            st.metric(
                label=f"{m['model']} – ROC-AUC",
                value=f"{m['roc_auc']:.3f}",
            )

    models_df = pd.DataFrame(
        [
            {
                "model": m["model"],
                "roc_auc": m["roc_auc"],
                "f1": m["f1"],
                "precision": m["precision"],
                "recall": m["recall"],
                "accuracy": m["accuracy"],
            }
            for m in metrics.get("models", [])
        ]
    )
    st.dataframe(models_df.set_index("model"))


def show_scored_customers_tab():
    st.header("Scored Customers View")

    if not config.SCORING_OUTPUT_PATH.exists():
        st.info(
            "No scored customers found. Run predictions first (`python -m src.predict`). "
            "If you just scored, click the **Rerun** button."
        )
        return

    df = pd.read_csv(config.SCORING_OUTPUT_PATH)
    if "p_will_buy_again" not in df.columns:
        st.warning("Scored file does not contain 'p_will_buy_again'.")
        return

    df["segment_prob"] = df["p_will_buy_again"].apply(segment_probability)

    st.subheader("Summary by Probability Segment")
    seg_summary = (
        df.groupby("segment_prob")
        .agg(
            customers=("segment_prob", "size"),
            avg_probability=("p_will_buy_again", "mean"),
        )
        .reset_index()
        .sort_values("avg_probability", ascending=False)
    )
    st.dataframe(seg_summary)

    st.subheader("Probability Distribution")
    st.bar_chart(df["p_will_buy_again"])

    st.subheader("Explore Customers")
    selected_segment = st.selectbox(
        "Filter by probability segment", options=["All", "High", "Medium", "Low"]
    )
    if selected_segment != "All":
        df = df[df["segment_prob"] == selected_segment]

    if config.ID_COL in df.columns:
        st.dataframe(
            df.sort_values("p_will_buy_again", ascending=False).set_index(config.ID_COL)
        )
    else:
        st.dataframe(df.sort_values("p_will_buy_again", ascending=False))


def show_manual_prediction_tab():
    st.header("What-if Scenario: Single Customer")
    model = load_model()
    if model is None:
        st.warning("No trained model found. Train models first (`python -m src.train`).")
        return

    st.markdown("Fill in a hypothetical customer profile to estimate the chance of buying again.")

    col1, col2, col3 = st.columns(3)

    with col1:
        recency_days = st.number_input("Recency (days since last purchase)", min_value=0, value=30)
        frequency_12m = st.number_input("Frequency (orders last 12 months)", min_value=0, value=3)
    with col2:
        monetary_12m = st.number_input("Monetary (revenue last 12 months)", min_value=0.0, value=500.0)
        avg_order_value = st.number_input("Average order value", min_value=0.0, value=150.0)
    with col3:
        tenure_months = st.number_input("Tenure (months since first purchase)", min_value=0, value=12)

    country = st.text_input("Country", value="USA")
    channel = st.selectbox("Channel", options=["online", "retail", "other"])
    segment = st.selectbox("Segment", options=["consumer", "SME", "enterprise"])

    if st.button("Predict"):
        sample = pd.DataFrame(
            [
                {
                    "recency_days": recency_days,
                    "frequency_12m": frequency_12m,
                    "monetary_12m": monetary_12m,
                    "avg_order_value": avg_order_value,
                    "tenure_months": tenure_months,
                    "country": country,
                    "channel": channel,
                    "segment": segment,
                }
            ]
        )
        proba = float(model.predict_proba(sample)[:, 1][0])
        seg = segment_probability(proba)

        st.metric(
            label="Estimated probability of buying again",
            value=f"{proba:.2%}",
            delta=None,
        )
        st.write(f"Segment: **{seg}** probability customer.")


def main():
    tab_overview, tab_scored, tab_manual = st.tabs(
        ["📊 Model & Business View", "👥 Scored Customers", "🔍 What-if (Single Customer)"]
    )

    with tab_overview:
        show_overview_tab()
    with tab_scored:
        show_scored_customers_tab()
    with tab_manual:
        show_manual_prediction_tab()


if __name__ == "__main__":
    main()

