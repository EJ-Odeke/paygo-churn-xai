import os as _os; from pathlib import Path as _P; _os.chdir(_P(__file__).resolve().parent.parent)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import json

from pathlib import Path
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss
)

st.set_page_config(
    page_title="Model Monitoring",
    page_icon="ðŸ“¡",
    layout="wide"
)

from branding import apply_branding
apply_branding()


BASE = Path(__file__).resolve().parent.parent


# Load model and reference data
@st.cache_resource
def load_model():

    model = joblib.load(
        BASE / "models/model_xgboost_deployment.joblib"
    )

    with open(BASE / "models/model_config.json") as f:
        config = json.load(f)

    return model, config


@st.cache_data
def load_reference():

    return pd.read_csv(
        BASE / "data/model_data.csv"
    )


model, config = load_model()
reference = load_reference()

features = config["features"]
threshold = config["threshold"]


# Population Stability Index
def calculate_psi(expected, actual, bins=10):

    expected = pd.Series(expected).dropna().to_numpy()
    actual = pd.Series(actual).dropna().to_numpy()

    if len(expected) == 0 or len(actual) == 0:
        return np.nan

    edges = np.unique(
        np.quantile(
            expected,
            np.linspace(0, 1, bins + 1)
        )
    )

    if len(edges) < 3:

        unique_values = np.unique(expected)

        if len(unique_values) == 1:

            value = unique_values[0]

            edges = np.array([
                -np.inf,
                value,
                np.nextafter(value, np.inf),
                np.inf
            ])

        else:

            midpoint = (
                unique_values[0]
                + unique_values[-1]
            ) / 2

            edges = np.array([
                -np.inf,
                midpoint,
                np.inf
            ])

    else:

        edges[0] = -np.inf
        edges[-1] = np.inf

    expected_counts = np.histogram(
        expected, bins=edges
    )[0]

    actual_counts = np.histogram(
        actual, bins=edges
    )[0]

    # Smooth zero-frequency bins
    expected_pct = (
        expected_counts + 0.5
    ) / (
        expected_counts.sum()
        + 0.5 * len(expected_counts)
    )

    actual_pct = (
        actual_counts + 0.5
    ) / (
        actual_counts.sum()
        + 0.5 * len(actual_counts)
    )

    return float(
        np.sum(
            (actual_pct - expected_pct)
            * np.log(actual_pct / expected_pct)
        )
    )


def drift_status(psi):

    if pd.isna(psi):
        return "Unavailable"

    if psi >= 0.25:
        return "Significant Drift"

    if psi >= 0.10:
        return "Moderate Drift"

    return "Stable"


def assign_segments(probabilities):

    return pd.cut(
        probabilities,
        [
            0,
            config["segments"]["low"],
            config["segments"]["high"],
            np.inf
        ],
        labels=["Low", "Medium", "High"],
        right=False
    )


# Header
st.title("ðŸ“¡ Model Monitoring Centre")

st.markdown(
    "Monitor data quality, population changes, prediction "
    "stability and model performance over time."
)

st.caption(
    "MLOps | Data Drift | Prediction Drift | Model Governance"
)

st.info(
    "The development dataset is used as the reference "
    "population. Monitoring compares it with an uploaded "
    "customer dataset."
)

st.divider()

# 1. Reference population
st.subheader("1. Reference Population")

reference_X = reference[features].apply(
    pd.to_numeric,
    errors="coerce"
)

reference_risk = model.predict_proba(
    reference_X
)[:, 1]

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Reference Customers",
    f"{len(reference):,}"
)

c2.metric(
    "Monitored Features",
    len(features)
)

c3.metric(
    "Reference Mean Risk",
    f"{reference_risk.mean():.1%}"
)

c4.metric(
    "Decision Threshold",
    f"{threshold:.0%}"
)

# 2. Monitoring dataset
st.divider()

st.subheader("2. Monitoring Dataset")

source = st.radio(
    "Select Monitoring Source",
    [
        "Upload New Customer Data",
        "Simulated Drift Demonstration"
    ],
    horizontal=True
)

if source == "Upload New Customer Data":

    uploaded = st.file_uploader(
        "Upload CSV or Excel monitoring dataset",
        type=["csv", "xlsx"]
    )

    if uploaded is None:

        st.info(
            "Upload a dataset containing the required "
            "engineered model features."
        )

        st.stop()

    try:

        if uploaded.name.lower().endswith(".csv"):
            current = pd.read_csv(uploaded)
        else:
            current = pd.read_excel(uploaded)

    except Exception as e:

        st.error(f"Unable to read dataset: {e}")
        st.stop()

else:

    st.warning(
        "Demonstration mode uses sampled development data "
        "with artificial feature changes. It does not "
        "represent actual production drift."
    )

    sample_size = st.slider(
        "Demonstration Sample Size",
        100,
        min(5000, len(reference)),
        1000,
        step=100
    )

    shift = st.slider(
        "Artificial Feature Shift (%)",
        0, 100, 30
    ) / 100

    current = reference.sample(
        n=sample_size,
        random_state=42
    ).copy()

    current["repayment_rate"] *= (1 - shift)
    current["payment_3m"] *= (1 - shift)
    current["avg_payment_3m"] *= (1 - shift)
    current["contact_intensity"] *= (1 + shift)

    # Keep payment frequency consistent
    current["payment_frequency"] = (
        current["payment_3m"]
        / current["avg_payment_3m"].replace(0, np.nan)
    )

    # Remove historical outcomes from artificial profiles
    current = current.drop(
        columns=["churn"],
        errors="ignore"
    )


# 3. Validate incoming data
if current.empty:

    st.error("The monitoring dataset is empty.")
    st.stop()

missing = [
    f for f in features
    if f not in current.columns
]

if missing:

    st.error("Required model features are missing.")
    st.write(missing)
    st.stop()

current_X = current[features].apply(
    pd.to_numeric,
    errors="coerce"
)

invalid = (
    current[features].notna()
    & current_X.isna()
).sum()

if invalid.sum() > 0:

    st.error("Invalid non-numeric feature values.")
    st.write(invalid[invalid > 0])
    st.stop()

if np.isinf(current_X.to_numpy()).any():

    st.error("Infinite feature values detected.")
    st.stop()

if current_X.isna().all(axis=1).any():

    st.error(
        "Some customer records have no usable features."
    )

    st.stop()

current_risk = model.predict_proba(
    current_X
)[:, 1]

# 4. Calculate feature drift
records = []

for feature in features:

    psi = calculate_psi(
        reference_X[feature],
        current_X[feature]
    )

    reference_missing = (
        reference_X[feature].isna().mean() * 100
    )

    current_missing = (
        current_X[feature].isna().mean() * 100
    )

    records.append({
        "Feature": feature,
        "PSI": psi,
        "Status": drift_status(psi),
        "Reference Mean": reference_X[feature].mean(),
        "Current Mean": current_X[feature].mean(),
        "Reference Missing (%)": reference_missing,
        "Current Missing (%)": current_missing,
        "Missing Change (pp)": (
            current_missing - reference_missing
        )
    })

drift = pd.DataFrame(records).sort_values(
    "PSI",
    ascending=False
)

prediction_psi = calculate_psi(
    reference_risk,
    current_risk
)

significant = (
    drift["Status"] == "Significant Drift"
).sum()

moderate = (
    drift["Status"] == "Moderate Drift"
).sum()

unavailable = (
    drift["Status"] == "Unavailable"
).sum()

# Monitoring summary
st.divider()

st.subheader("3. Monitoring Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Customers Monitored",
    f"{len(current):,}"
)

c2.metric(
    "Significant Feature Drift",
    int(significant)
)

c3.metric(
    "Moderate Feature Drift",
    int(moderate)
)

c4.metric(
    "Prediction PSI",
    f"{prediction_psi:.4f}"
)

if significant > 0 or prediction_psi >= 0.25:

    st.error(
        "Significant distribution changes detected. "
        "Investigate before relying on predictions."
    )

elif moderate > 0 or prediction_psi >= 0.10:

    st.warning(
        "Moderate drift detected. Further review is recommended."
    )

elif unavailable > 0:

    st.warning(
        "Some features could not be assessed for drift."
    )

else:

    st.success(
        "No material drift detected under the configured "
        "PSI thresholds."
    )

if len(current) < 500:

    st.warning(
        "Small monitoring samples may produce unstable "
        "drift estimates."
    )

st.caption(
    "PSI thresholds are monitoring heuristics, "
    "not statistical significance tests."
)

tabs = st.tabs([
    "Feature Drift",
    "Prediction Drift",
    "Data Quality",
    "Outcome Performance",
    "Governance"
])

# 5. Feature drift
with tabs[0]:

    st.subheader("Feature Distribution Stability")

    colors = {
        "Stable": "#16A34A",
        "Moderate Drift": "#F59E0B",
        "Significant Drift": "#DC2626",
        "Unavailable": "#64748B"
    }

    fig = px.bar(
        drift.sort_values("PSI"),
        x="PSI",
        y="Feature",
        color="Status",
        orientation="h",
        color_discrete_map=colors,
        title="Population Stability Index by Feature",
        text_auto=".3f"
    )

    fig.add_vline(
        x=0.10,
        line_dash="dash",
        line_color="#F59E0B"
    )

    fig.add_vline(
        x=0.25,
        line_dash="dash",
        line_color="#DC2626"
    )

    fig.update_layout(height=650)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        drift.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Individual Feature Investigation")

    selected_feature = st.selectbox(
        "Select Feature",
        features
    )

    comparison = pd.concat([
        pd.DataFrame({
            "Value": reference_X[selected_feature],
            "Population": "Reference"
        }),
        pd.DataFrame({
            "Value": current_X[selected_feature],
            "Population": "Current"
        })
    ], ignore_index=True)

    fig = px.histogram(
        comparison,
        x="Value",
        color="Population",
        barmode="overlay",
        histnorm="probability",
        opacity=0.55,
        nbins=40,
        title=f"Distribution: {selected_feature}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Feature PSI excludes missing observations. "
        "Missing-value changes are assessed separately."
    )

# 6. Prediction drift
with tabs[1]:

    st.subheader("Prediction Distribution Monitoring")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Reference Mean Risk",
        f"{reference_risk.mean():.1%}"
    )

    c2.metric(
        "Current Mean Risk",
        f"{current_risk.mean():.1%}",
        delta=(
            f"{(current_risk.mean() - reference_risk.mean()) * 100:+.2f} pp"
        ),
        delta_color="off"
    )

    c3.metric(
        "Prediction Drift Status",
        drift_status(prediction_psi)
    )

    comparison = pd.concat([
        pd.DataFrame({
            "Probability": reference_risk,
            "Population": "Reference"
        }),
        pd.DataFrame({
            "Probability": current_risk,
            "Population": "Current"
        })
    ], ignore_index=True)

    fig = px.histogram(
        comparison,
        x="Probability",
        color="Population",
        histnorm="probability",
        barmode="overlay",
        opacity=0.55,
        nbins=30,
        title="Predicted Churn Probability Distribution"
    )

    fig.update_xaxes(tickformat=".0%")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Compare risk segment proportions
    ref_segments = pd.Series(
        assign_segments(reference_risk)
    ).value_counts(normalize=True)

    cur_segments = pd.Series(
        assign_segments(current_risk)
    ).value_counts(normalize=True)

    segment_comparison = pd.DataFrame({
        "Reference": ref_segments,
        "Current": cur_segments
    }).fillna(0)

    segment_comparison = segment_comparison.reindex(
        ["Low", "Medium", "High"]
    )

    fig = px.bar(
        segment_comparison,
        barmode="group",
        title="Risk Segment Distribution Changes"
    )

    fig.update_yaxes(tickformat=".0%")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Prediction drift does not independently establish "
        "performance degradation or concept drift."
    )

# 7. Data quality
with tabs[2]:

    st.subheader("Incoming Data Quality")

    duplicate_ids = (
        int(current["customer_id"].duplicated().sum())
        if "customer_id" in current.columns
        else None
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Missing Feature Values",
        f"{current_X.isna().sum().sum():,}"
    )

    c2.metric(
        "Incomplete Customer Records",
        f"{current_X.isna().any(axis=1).sum():,}"
    )

    c3.metric(
        "Duplicate Customer IDs",
        duplicate_ids
        if duplicate_ids is not None
        else "Unavailable"
    )

    quality = drift[[
        "Feature",
        "Reference Missing (%)",
        "Current Missing (%)",
        "Missing Change (pp)"
    ]].copy()

    st.dataframe(
        quality.round(3),
        hide_index=True,
        use_container_width=True
    )

    fig = px.bar(
        quality,
        x="Feature",
        y=[
            "Reference Missing (%)",
            "Current Missing (%)"
        ],
        barmode="group",
        title="Missing Value Comparison"
    )

    fig.update_layout(height=450)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Basic domain validation
    checks = {
        "Age outside 18â€“100": (
            (current_X["age"] < 18)
            | (current_X["age"] > 100)
        ).sum(),

        "Negative repayment rate": (
            current_X["repayment_rate"] < 0
        ).sum(),

        "Negative recent payments": (
            current_X["payment_3m"] < 0
        ).sum(),

        "Invalid outbound share": (
            (current_X["outbound_share"] < 0)
            | (current_X["outbound_share"] > 1)
        ).sum(),

        "Invalid gender encoding": (
            current_X["gender_male"].notna()
            & ~current_X["gender_male"].isin([0, 1])
        ).sum(),

        "Negative tenure": (
            current_X["tenure"] < 0
        ).sum()
    }

    checks_df = pd.DataFrame({
        "Validation Check": list(checks.keys()),
        "Affected Records": list(checks.values())
    })

    st.subheader("Business Rule Validation")

    st.dataframe(
        checks_df,
        hide_index=True,
        use_container_width=True
    )

    if sum(checks.values()) > 0:

        st.warning(
            "Potential data quality violations detected. "
            "Review the affected features."
        )

# 8. Performance with observed outcomes
with tabs[3]:

    st.subheader("Observed Outcome Performance")

    if "churn" not in current.columns:

        st.info(
            "Actual churn outcomes are unavailable. "
            "Upload a dataset containing a binary churn "
            "column once customer outcomes have matured."
        )

    else:

        confirmed = st.checkbox(
            "Confirm that these are independent observations "
            "with mature churn outcomes and features recorded "
            "before the outcome."
        )

        if confirmed:

            y = pd.to_numeric(
                current["churn"],
                errors="coerce"
            )

            valid = y.isin([0, 1])

            y_true = y[valid].astype(int)
            probabilities = current_risk[valid.to_numpy()]

            predictions = (
                probabilities >= threshold
            ).astype(int)

            if len(y_true) == 0:

                st.error("No valid binary outcomes found.")

            else:

                both_classes = y_true.nunique() == 2

                observed = {
                    "ROC-AUC": (
                        roc_auc_score(y_true, probabilities)
                        if both_classes else np.nan
                    ),

                    "Average Precision": (
                        average_precision_score(
                            y_true, probabilities
                        )
                        if both_classes else np.nan
                    ),

                    "Accuracy": accuracy_score(
                        y_true, predictions
                    ),

                    "Precision": precision_score(
                        y_true, predictions,
                        zero_division=0
                    ),

                    "Recall": recall_score(
                        y_true, predictions,
                        zero_division=0
                    ),

                    "F1 Score": f1_score(
                        y_true, predictions,
                        zero_division=0
                    ),

                    "Brier Score": brier_score_loss(
                        y_true, probabilities
                    )
                }

                baseline = {
                    "ROC-AUC": 0.931,
                    "Average Precision": 0.955,
                    "Accuracy": 0.860,
                    "Precision": 0.895,
                    "Recall": 0.864,
                    "F1 Score": 0.879,
                    "Brier Score": 0.102
                }

                results = pd.DataFrame({
                    "Historical Evaluated Model": baseline,
                    "Current Deployment Model": observed
                })

                results["Difference"] = (
                    results["Current Deployment Model"]
                    - results["Historical Evaluated Model"]
                )

                st.metric(
                    "Customers with Valid Outcomes",
                    f"{len(y_true):,}"
                )

                st.dataframe(
                    results.round(4),
                    use_container_width=True
                )

                st.caption(
                    "The historical baseline relates to "
                    "the evaluated model. Current results "
                    "relate to the full-data refitted model. "
                    "Differences may reflect model and "
                    "population changes."
                )

                if not both_classes:

                    st.warning(
                        "Both outcome classes are required "
                        "for discrimination assessment."
                    )

        else:

            st.warning(
                "Performance evaluation requires independent "
                "data and correctly aligned outcome labels."
            )

# 9. Governance
with tabs[4]:

    st.subheader("Model Governance and Monitoring Policy")

    policy = pd.DataFrame({
        "Monitoring Component": [
            "Input schema validation",
            "Missing-value monitoring",
            "Feature distribution drift",
            "Prediction distribution drift",
            "Observed outcome performance",
            "Fairness and subgroup monitoring",
            "Automated retraining",
            "Production alerting"
        ],
        "Capability": [
            "Available",
            "Available",
            "Available",
            "Available",
            "Requires independent outcomes",
            "Future development",
            "Not implemented",
            "Not implemented"
        ]
    })

    st.dataframe(
        policy,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Recommended Monitoring Actions")

    if significant > 0:

        st.write(
            "Investigate features with significant drift "
            "and verify upstream data definitions."
        )

    if moderate > 0:

        st.write(
            "Review moderately shifted features "
            "and monitor subsequent batches."
        )

    if prediction_psi >= 0.10:

        st.write(
            "Review changes in customer risk distribution "
            "and assess calibration when outcomes mature."
        )

    st.write(
        "Require independent validation and approval "
        "before replacing or retraining the model."
    )

    st.subheader("PSI Interpretation")

    st.table(pd.DataFrame({
        "PSI Range": [
            "Below 0.10",
            "0.10 to below 0.25",
            "0.25 and above"
        ],
        "Interpretation": [
            "Stable",
            "Moderate drift",
            "Significant drift"
        ]
    }))

# 10. Export monitoring report
st.divider()

st.subheader("Export Monitoring Report")

report = drift.copy()

report["Monitoring Source"] = source
report["Reference Customers"] = len(reference)
report["Current Customers"] = len(current)
report["Prediction PSI"] = prediction_psi

st.download_button(
    "Download Monitoring Report",
    data=report.to_csv(index=False),
    file_name="model_monitoring_report.csv",
    mime="text/csv"
)

st.warning(
    "Research monitoring prototype. Drift thresholds are "
    "illustrative heuristics. This application does not "
    "perform automated production monitoring or retraining."
)
