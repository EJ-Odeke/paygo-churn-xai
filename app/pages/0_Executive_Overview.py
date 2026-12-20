import os as _os; from pathlib import Path as _P; _os.chdir(_P(__file__).resolve().parent.parent)

import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="PAYGo Churn Intelligence",
    page_icon="â˜€ï¸",
    layout="wide",
    initial_sidebar_state="expanded"
)

from branding import apply_branding
apply_branding()


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"

# Dashboard styling
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    [data-testid="stMetric"] {
        border: 1px solid #80808040;
        padding: 18px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Load research results
@st.cache_data
def load_results():
    segments = pd.read_csv(
        RESULTS / "table_risk_segments.csv"
    )
    importance = pd.read_csv(
        RESULTS / "table_shap_importance.csv",
        index_col=0
    )
    performance = pd.read_csv(
        RESULTS / "table_test_results.csv",
        index_col=0
    )
    return segments, importance, performance

segments, importance, performance = load_results()

# Sidebar
with st.sidebar:
    st.title("â˜€ï¸ PAYGo Intelligence")
    st.caption("Explainable AI for Customer Retention")
    st.divider()

    st.markdown("**Research Project**")
    st.write("Capstone II â€“ MAIDS")
    st.write("Odeke Elijah Faith")
    st.write("Ignite Energy Access Uganda")

    st.divider()
    st.info("Research prototype â€“ pending operational validation.")

# Header
st.title("PAYGo Churn Intelligence")

st.markdown(
    "AI-powered customer risk assessment, "
    "explainable predictions and retention prioritisation."
)

st.caption("Executive Overview | XGBoost Churn Prediction")

st.divider()

# Model performance indicators
st.subheader("Research and Model Performance")

xgb = performance.loc["XGBoost"]

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Research Population", "25,278")
c2.metric("Test Customers", f"{segments['customers'].sum():,}")
c3.metric("ROC-AUC", str(xgb["roc_auc"]).split()[0])
c4.metric("Accuracy", "86.0%")
c5.metric("Recall", "86.4%")

st.divider()

# Customer risk overview
st.subheader("Customer Risk Overview")

risk_colors = {
    "Low": "#16A34A",
    "Medium": "#F59E0B",
    "High": "#DC2626"
}

cols = st.columns(3)

for col, risk in zip(cols, ["Low", "Medium", "High"]):
    row = segments.loc[segments["segment"] == risk].iloc[0]

    with col:
        st.metric(
            f"{risk} Risk Customers",
            f"{int(row['customers']):,}"
        )
        st.caption(
            f"Observed churn rate: {row['churn_rate']:.1%}"
        )

left, right = st.columns(2)

with left:
    fig = px.pie(
        segments,
        names="segment",
        values="customers",
        hole=0.60,
        color="segment",
        color_discrete_map=risk_colors,
        title="Customer Risk Distribution"
    )

    fig.update_traces(textinfo="percent+label")
    st.plotly_chart(fig, use_container_width=True)

with right:
    fig = px.bar(
        segments,
        x="segment",
        y="churn_rate",
        color="segment",
        color_discrete_map=risk_colors,
        title="Observed Churn by Risk Segment",
        text_auto=".1%"
    )

    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(
        showlegend=False,
        xaxis_title="Risk Segment",
        yaxis_title="Observed Churn Rate"
    )

    st.plotly_chart(fig, use_container_width=True)

st.divider()

# Financial exposure
st.subheader("Risk-Weighted Financial Exposure")

total = segments["balance_at_risk"].sum()

medium = segments.loc[
    segments["segment"] == "Medium",
    "balance_at_risk"
].sum()

high = segments.loc[
    segments["segment"] == "High",
    "balance_at_risk"
].sum()

c1, c2, c3 = st.columns(3)

c1.metric("Total Exposure", f"UGX {total / 1e9:.2f}B")
c2.metric("Medium Risk", f"UGX {medium / 1e6:.1f}M")
c3.metric("High Risk", f"UGX {high / 1e9:.2f}B")

fig = px.bar(
    segments,
    x="segment",
    y="balance_at_risk",
    color="segment",
    color_discrete_map=risk_colors,
    title="Risk-Weighted Outstanding Balance",
    text_auto=".3s"
)

fig.update_layout(
    showlegend=False,
    xaxis_title="Risk Segment",
    yaxis_title="Outstanding Balance Exposure (UGX)"
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Risk-weighted balances represent potential financial "
    "exposure, not confirmed losses."
)

st.divider()

# Explainable AI
st.subheader("What Drives Customer Churn?")

top = importance.nlargest(10, "mean_abs_shap").reset_index()
top = top.rename(columns={top.columns[0]: "Feature"})

top["Feature"] = (
    top["Feature"].str.replace("_", " ").str.title()
)

fig = px.bar(
    top.sort_values("mean_abs_shap"),
    x="mean_abs_shap",
    y="Feature",
    orientation="h",
    color="mean_abs_shap",
    color_continuous_scale="Blues",
    title="Top 10 Churn Prediction Drivers"
)

fig.update_layout(
    coloraxis_showscale=False,
    xaxis_title="Mean Absolute SHAP Value",
    yaxis_title=""
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    "SHAP values explain model predictions, "
    "not causal relationships."
)

st.divider()

# Model comparison
st.subheader("Model Performance Comparison")

st.dataframe(
    performance,
    use_container_width=True
)

# Research documentation
with st.expander("View Model Card"):
    st.text(
        (RESULTS / "model_card.txt").read_text(
            encoding="utf-8"
        )
    )

st.divider()

st.caption(
    "Capstone II | Explainable AI for PAYGo Solar Churn Prediction "
    "| Odeke Elijah Faith | 2026"
)
