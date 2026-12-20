import os as _os; from pathlib import Path as _P; _os.chdir(_P(__file__).resolve().parent.parent)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import shap
import json

from pathlib import Path

st.set_page_config(
    page_title="Batch Prediction",
    page_icon="ðŸ“‚",
    layout="wide"
)

from branding import apply_branding
apply_branding()


BASE = Path(__file__).resolve().parent.parent

# Load trained model and configuration
@st.cache_resource
def load_model():
    model = joblib.load(
        BASE / "models/model_xgboost_deployment.joblib"
    )

    with open(BASE / "models/model_config.json") as f:
        config = json.load(f)

    explainer = shap.TreeExplainer(
        model.named_steps["model"]
    )

    return model, config, explainer


model, config, explainer = load_model()
features = config["features"]

st.title("ðŸ“‚ Batch Customer Prediction")

st.markdown(
    "Upload customer data to generate churn probabilities, "
    "risk segments and individual prediction explanations."
)

st.caption("Bulk Scoring | XGBoost | TreeSHAP")

st.divider()

# 1. Download input template
st.subheader("1. Prepare Customer Data")

template = pd.DataFrame(
    columns=["customer_id"] + features
)

st.download_button(
    "Download Input Template",
    data=template.to_csv(index=False),
    file_name="customer_prediction_template.csv",
    mime="text/csv"
)

with st.expander("Required Model Features"):
    st.dataframe(
        pd.DataFrame({
            "Required Feature": features
        }),
        hide_index=True,
        use_container_width=True
    )

st.info(
    "Uploaded data must contain the same engineered features, "
    "definitions and units used during model training."
)

# 2. Upload customer data
st.subheader("2. Upload Customer Dataset")

uploaded = st.file_uploader(
    "Select CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded is None:
    st.stop()

try:
    if uploaded.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded)
    else:
        df = pd.read_excel(uploaded)

except Exception as e:
    st.error(f"Unable to read file: {e}")
    st.stop()

if df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

# 3. Validate uploaded data
st.subheader("3. Data Validation")

required = ["customer_id"] + features
missing = [c for c in required if c not in df.columns]

if missing:
    st.error("Required columns are missing:")
    st.write(missing)
    st.stop()

if df["customer_id"].isna().any():
    st.error("Customer IDs contain missing values.")
    st.stop()

if df["customer_id"].duplicated().any():
    st.error("Duplicate customer IDs detected.")
    st.stop()

X = df[features].apply(pd.to_numeric, errors="coerce")

invalid = (df[features].notna() & X.isna()).sum()

if invalid.sum() > 0:
    st.error("Non-numeric values detected in model features.")
    st.write(invalid[invalid > 0])
    st.stop()

if np.isinf(X.to_numpy()).any():
    st.error("Infinite feature values detected.")
    st.stop()

if X.isna().all(axis=1).any():
    st.error("Some customers have no usable model features.")
    st.stop()

c1, c2, c3 = st.columns(3)

c1.metric("Customers Uploaded", f"{len(df):,}")
c2.metric("Required Features", len(features))
c3.metric("Missing Feature Values", int(X.isna().sum().sum()))

st.success("Basic input validation passed.")

with st.expander("Preview Uploaded Data"):
    st.dataframe(
        df.head(10),
        use_container_width=True
    )

include_shap = st.checkbox(
    "Include top SHAP risk drivers for every customer",
    value=True
)

st.caption(
    "SHAP explanations may increase processing time "
    "for large datasets."
)

# 4. Generate batch predictions
@st.cache_data(show_spinner=False)
def score_batch(df, X, config, include_shap, _model, _explainer):

    scored = df.copy()

    scored["churn_risk"] = _model.predict_proba(X)[:, 1]

    scored["segment"] = pd.cut(
        scored["churn_risk"],
        [
            0,
            config["segments"]["low"],
            config["segments"]["high"],
            np.inf
        ],
        labels=["Low", "Medium", "High"],
        right=False
    )

    scored["intervention_flag"] = (
        scored["churn_risk"] >= config["threshold"]
    )

    if "outstanding_balance" in scored.columns:

        balance = pd.to_numeric(
            scored["outstanding_balance"],
            errors="coerce"
        )

        scored["balance_at_risk"] = (
            scored["churn_risk"] * balance.where(balance >= 0)
        )

    # Calculate individual SHAP explanations
    if include_shap:

        prep = _model.named_steps["prep"]

        Xt = pd.DataFrame(
            prep.transform(X),
            columns=prep.get_feature_names_out()
        )

        Xt.columns = Xt.columns.str.replace(
            "imp__", "", regex=False
        )

        sv = _explainer(Xt)

        names = np.array(Xt.columns)
        values = sv.values

        # Rank positive SHAP contributions
        ranked = np.argsort(-values, axis=1)

        rows = np.arange(len(scored))

        for i in range(3):

            idx = ranked[:, i]
            contribution = values[rows, idx]

            scored[f"risk_driver_{i+1}"] = np.where(
                contribution > 0,
                names[idx],
                "None"
            )

            scored[f"driver_{i+1}_shap"] = np.where(
                contribution > 0,
                contribution,
                np.nan
            )

        # Strongest risk-reducing contribution
        idx = np.argmin(values, axis=1)
        contribution = values[rows, idx]

        scored["protective_driver"] = np.where(
            contribution < 0,
            names[idx],
            "None"
        )

    return scored.sort_values(
        "churn_risk", ascending=False
    )


if not st.toggle("Generate Batch Predictions"):
    st.stop()

with st.spinner("Scoring customers and generating explanations..."):

    scored = score_batch(
        df, X, config, include_shap, model, explainer
    )

# 5. Prediction summary
st.divider()
st.subheader("4. Batch Prediction Results")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Customers Scored", f"{len(scored):,}")

c2.metric(
    "Average Churn Probability",
    f"{scored['churn_risk'].mean():.1%}"
)

c3.metric(
    "High-Risk Customers",
    f"{(scored['segment'] == 'High').sum():,}"
)

c4.metric(
    "Intervention Candidates",
    f"{scored['intervention_flag'].sum():,}"
)

# 6. Visualise prediction results
colors = {
    "Low": "#16A34A",
    "Medium": "#F59E0B",
    "High": "#DC2626"
}

left, right = st.columns(2)

with left:

    summary = (
        scored["segment"]
        .value_counts()
        .rename_axis("Segment")
        .reset_index(name="Customers")
    )

    fig = px.pie(
        summary,
        names="Segment",
        values="Customers",
        hole=0.6,
        color="Segment",
        color_discrete_map=colors,
        title="Risk Segment Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

with right:

    fig = px.histogram(
        scored,
        x="churn_risk",
        color="segment",
        nbins=30,
        color_discrete_map=colors,
        title="Churn Probability Distribution"
    )

    fig.update_xaxes(tickformat=".0%")

    fig.update_layout(
        xaxis_title="Predicted Churn Probability",
        yaxis_title="Customers"
    )

    st.plotly_chart(fig, use_container_width=True)

# 7. Summarise individual SHAP drivers
if include_shap:

    st.subheader("5. Leading Risk Drivers Across Customers")

    drivers = (
        scored["risk_driver_1"]
        .loc[lambda s: s != "None"]
        .value_counts()
        .rename_axis("Feature")
        .reset_index(name="Customers")
    )

    drivers["Feature"] = (
        drivers["Feature"]
        .str.replace("_", " ")
        .str.title()
    )

    fig = px.bar(
        drivers.head(10).sort_values("Customers"),
        x="Customers",
        y="Feature",
        orientation="h",
        title="Most Frequent Leading SHAP Risk Drivers"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "This chart counts the strongest positive SHAP driver "
        "for each customer. It does not establish causal effects."
    )

# 8. Filter scored customers
st.divider()
st.subheader("Customer Prediction Database")

selected_segments = st.multiselect(
    "Filter Risk Segments",
    ["Low", "Medium", "High"],
    default=["Low", "Medium", "High"]
)

filtered = scored[
    scored["segment"].isin(selected_segments)
].copy()

columns = [
    "customer_id",
    "churn_risk",
    "segment",
    "intervention_flag"
]

if "balance_at_risk" in scored.columns:
    columns.append("balance_at_risk")

if include_shap:
    columns += [
        "risk_driver_1",
        "risk_driver_2",
        "risk_driver_3",
        "protective_driver"
    ]

view = filtered[columns].copy()
view["churn_risk"] *= 100

st.dataframe(
    view,
    hide_index=True,
    use_container_width=True,
    height=500,
    column_config={
        "customer_id": "Customer ID",

        "churn_risk": st.column_config.ProgressColumn(
            "Churn Probability",
            min_value=0,
            max_value=100,
            format="%.1f%%"
        ),

        "segment": "Risk Segment",
        "intervention_flag": "Intervention Flag",
        "risk_driver_1": "Primary Risk Driver",
        "risk_driver_2": "Secondary Risk Driver",
        "risk_driver_3": "Third Risk Driver",
        "protective_driver": "Risk-Reducing Driver",
        "balance_at_risk": "Risk-Weighted Balance (UGX)"
    }
)

# 9. Download scored results
st.subheader("Export Predictions")

left, right = st.columns(2)

with left:

    st.download_button(
        "Download All Predictions",
        data=scored.to_csv(index=False),
        file_name="batch_churn_predictions.csv",
        mime="text/csv"
    )

with right:

    st.download_button(
        "Download Filtered Predictions",
        data=filtered.to_csv(index=False),
        file_name="filtered_churn_predictions.csv",
        mime="text/csv"
    )

st.warning(
    "Research prototype. Predictions require independent "
    "validation. Keep uploaded customer data and exported "
    "predictions confidential."
)
