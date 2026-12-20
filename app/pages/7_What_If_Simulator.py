import os as _os; from pathlib import Path as _P; _os.chdir(_P(__file__).resolve().parent.parent)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import shap
import json

from pathlib import Path

st.set_page_config(
    page_title="What-If Simulator",
    page_icon="ðŸ”¬",
    layout="wide"
)

from branding import apply_branding
apply_branding()


BASE = Path(__file__).resolve().parent.parent


# Load model and customer data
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


@st.cache_data
def load_data():

    return pd.read_csv(
        BASE / "data/model_data.csv"
    )


model, config, explainer = load_model()
df = load_data()

features = config["features"]
threshold = config["threshold"]


def get_segment(probability):

    if probability >= config["segments"]["high"]:
        return "High"

    if probability >= config["segments"]["low"]:
        return "Medium"

    return "Low"


def get_shap(X):

    prep = model.named_steps["prep"]

    transformed = pd.DataFrame(
        prep.transform(X),
        columns=prep.get_feature_names_out()
    )

    transformed.columns = (
        transformed.columns.str.replace(
            "imp__", "", regex=False
        )
    )

    values = explainer(transformed)

    return pd.Series(
        values.values[0],
        index=transformed.columns
    )


# Header
st.title("ðŸ”¬ What-If Scenario Simulator")

st.markdown(
    "Explore how hypothetical changes in customer "
    "characteristics influence predicted churn risk."
)

st.caption(
    "Scenario Analysis | Model Sensitivity | Explainable AI"
)

st.warning(
    "This simulator measures model sensitivity. "
    "It does not estimate the causal effectiveness "
    "of retention interventions."
)

st.divider()

# 1. Select customer
st.subheader("1. Select Customer")

customer_ids = df["customer_id"].unique().tolist()

selected_id = st.session_state.get(
    "selected_customer_id"
)

default_index = (
    customer_ids.index(selected_id)
    if selected_id in customer_ids
    else None
)

customer_id = st.selectbox(
    "Customer ID",
    customer_ids,
    index=default_index,
    placeholder="Search or select a customer"
)

if customer_id is None:

    st.info("Select a customer to begin simulation.")
    st.stop()

customer = df.loc[
    df["customer_id"] == customer_id
].iloc[[0]].copy()

original = customer[features].copy()

scenario = original.copy()

original_risk = float(
    model.predict_proba(original)[0, 1]
)

original_segment = get_segment(original_risk)

balance = float(
    customer["outstanding_balance"].iloc[0]
)

# 2. Original customer profile
st.subheader("2. Original Customer Profile")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Original Churn Risk",
    f"{original_risk:.1%}"
)

c2.metric(
    "Risk Segment",
    original_segment
)

c3.metric(
    "Outstanding Balance",
    f"UGX {balance:,.0f}"
)

c4.metric(
    "Repayment Rate",
    f"{original['repayment_rate'].iloc[0]:.1f}%"
)

st.divider()

# 3. Scenario controls
st.subheader("3. Configure Hypothetical Scenario")

scenario_name = st.text_input(
    "Scenario Name",
    value="Customer Retention Scenario",
    key=f"scenario_name_{customer_id}"
)

editable_features = {
    "repayment_rate": "Repayment Rate (%)",
    "payment_3m": "Payments in Last 3 Months (UGX)",
    "avg_payment_3m": "Average Recent Payment (UGX)",
    "volatility_3m": "Payment Volatility",
    "outbound_calls": "Outbound Calls",
    "unanswered_calls": "Unanswered Calls",
    "received_calls": "Received Calls",
    "ivr_calls": "IVR Calls",
    "csat_calls": "CSAT Calls",
    "contact_intensity": "Contact Intensity",
    "outbound_share": "Outbound Call Share",
    "service_issue_rate": "Service Issue Rate",
    "repossession_tickets": "Repossession Tickets"
}

selected_features = st.multiselect(
    "Features to Modify",
    options=list(editable_features.keys()),
    default=["repayment_rate", "payment_3m"],
    format_func=lambda x: editable_features[x],
    key=f"features_{customer_id}"
)

count_features = {
    "outbound_calls",
    "unanswered_calls",
    "received_calls",
    "ivr_calls",
    "csat_calls",
    "repossession_tickets"
}

columns = st.columns(2)

for i, feature in enumerate(selected_features):

    original_value = original[feature].iloc[0]

    with columns[i % 2]:

        if pd.isna(original_value):

            st.caption(
                f"{editable_features[feature]}: "
                "original value is missing."
            )

            default = 0.0

        else:

            default = float(original_value)

        if feature in count_features:

            value = st.number_input(
                editable_features[feature],
                min_value=0,
                value=max(0, int(default)),
                step=1,
                key=f"{customer_id}_{feature}"
            )

        elif feature == "outbound_share":

            value = st.number_input(
                editable_features[feature],
                min_value=0.0,
                max_value=1.0,
                value=float(np.clip(default, 0, 1)),
                step=0.01,
                key=f"{customer_id}_{feature}"
            )

        else:

            value = st.number_input(
                editable_features[feature],
                min_value=0.0,
                value=max(0.0, default),
                step=1000.0 if feature in [
                    "payment_3m",
                    "avg_payment_3m"
                ] else 0.1,
                key=f"{customer_id}_{feature}"
            )

        scenario[feature] = value


# Recalculate payment frequency
if any(
    f in selected_features
    for f in ["payment_3m", "avg_payment_3m"]
):

    payment = scenario["payment_3m"].iloc[0]
    average = scenario["avg_payment_3m"].iloc[0]

    scenario["payment_frequency"] = (
        payment / average
        if pd.notna(average) and average > 0
        else np.nan
    )

# Check selected feature consistency
warnings = []

if scenario["repayment_rate"].iloc[0] > 100:

    warnings.append(
        "Repayment rate exceeds 100%. "
        "Verify that this is consistent with "
        "the original feature definition."
    )

if any(
    f in selected_features
    for f in [
        "outbound_calls",
        "received_calls",
        "unanswered_calls",
        "ivr_calls",
        "csat_calls"
    ]
):

    warnings.append(
        "Call-count changes may affect contact intensity "
        "and outbound share. These related features must "
        "remain consistent with the original engineering rules."
    )

if "repayment_rate" in selected_features:

    warnings.append(
        "Repayment rate is a derived historical feature. "
        "Changing it directly represents a hypothetical "
        "model input rather than a simulated payment transaction."
    )

for warning in warnings:

    st.warning(warning)

st.caption(
    "Customer records remain unchanged. Hypothetical "
    "inputs may not represent feasible real-world profiles."
)

# 4. Generate scenario predictions
scenario_risk = float(
    model.predict_proba(scenario)[0, 1]
)

scenario_segment = get_segment(scenario_risk)

risk_change = scenario_risk - original_risk

original_exposure = original_risk * balance
scenario_exposure = scenario_risk * balance

exposure_change = (
    scenario_exposure - original_exposure
)

st.divider()

st.subheader("4. Scenario Results")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Original Probability",
    f"{original_risk:.1%}"
)

c2.metric(
    "Simulated Probability",
    f"{scenario_risk:.1%}",
    delta=f"{risk_change * 100:+.2f} pp",
    delta_color="inverse"
)

c3.metric(
    "Simulated Risk Segment",
    scenario_segment
)

c4.metric(
    "Exposure Change",
    f"UGX {exposure_change:+,.0f}",
    delta_color="off"
)

# Compare original and simulated probabilities
comparison = pd.DataFrame({
    "Profile": ["Original", "Simulated"],
    "Probability": [
        original_risk,
        scenario_risk
    ]
})

fig = px.bar(
    comparison,
    x="Profile",
    y="Probability",
    color="Profile",
    color_discrete_map={
        "Original": "#64748B",
        "Simulated": "#2563EB"
    },
    text_auto=".1%",
    title="Original vs Simulated Churn Probability"
)

fig.add_hline(
    y=threshold,
    line_dash="dash",
    line_color="#DC2626",
    annotation_text="Classification threshold"
)

fig.update_yaxes(
    tickformat=".0%",
    range=[0, 1.1]
)

fig.update_layout(
    height=400,
    showlegend=False,
    xaxis_title="",
    yaxis_title="Predicted Churn Probability"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

if risk_change < -0.0001:

    st.success(
        f"The hypothetical scenario reduces predicted "
        f"churn risk by {abs(risk_change) * 100:.2f} "
        "percentage points."
    )

elif risk_change > 0.0001:

    st.warning(
        f"The hypothetical scenario increases predicted "
        f"churn risk by {risk_change * 100:.2f} "
        "percentage points."
    )

else:

    st.info(
        "The selected scenario produces no material "
        "change in predicted churn probability."
    )

# 5. Compare customer features
st.divider()

st.subheader("5. Customer Profile Comparison")

profile = pd.DataFrame({
    "Original": original.iloc[0],
    "Simulated": scenario.iloc[0]
})

profile["Change"] = (
    profile["Simulated"] - profile["Original"]
)

same = (
    profile["Original"].eq(profile["Simulated"])
    | (
        profile["Original"].isna()
        & profile["Simulated"].isna()
    )
)

changed = profile.loc[~same].copy()

if changed.empty:

    st.info("No customer features have been modified.")

else:

    st.dataframe(
        changed.round(4),
        use_container_width=True
    )

with st.expander("View Complete Customer Profile"):

    st.dataframe(
        profile.round(4),
        use_container_width=True
    )

# 6. Comparative SHAP analysis
st.divider()

st.subheader("6. Comparative SHAP Explanations")

original_shap = get_shap(original)
scenario_shap = get_shap(scenario)

shap_comparison = pd.DataFrame({
    "Original": original_shap,
    "Simulated": scenario_shap
})

shap_comparison["Change"] = (
    shap_comparison["Simulated"]
    - shap_comparison["Original"]
)

shap_comparison["Absolute Change"] = (
    shap_comparison["Change"].abs()
)

top = shap_comparison.sort_values(
    "Absolute Change",
    ascending=False
).head(10)

chart_data = top[
    ["Original", "Simulated"]
].reset_index()

chart_data = chart_data.rename(
    columns={chart_data.columns[0]: "Feature"}
)

chart_data["Feature"] = (
    chart_data["Feature"]
    .str.replace("_", " ")
    .str.title()
)

chart_data = chart_data.melt(
    id_vars="Feature",
    var_name="Profile",
    value_name="SHAP Contribution"
)

fig = px.bar(
    chart_data,
    x="SHAP Contribution",
    y="Feature",
    color="Profile",
    orientation="h",
    barmode="group",
    color_discrete_map={
        "Original": "#64748B",
        "Simulated": "#2563EB"
    },
    title="Changes in Feature Contributions"
)

fig.add_vline(
    x=0,
    line_color="grey"
)

fig.update_layout(
    height=550,
    xaxis_title="SHAP Contribution (Log-Odds)",
    yaxis_title=""
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.caption(
    "SHAP contributions explain changes in model "
    "log-odds. They are not direct percentage-point "
    "changes in churn probability."
)

st.subheader("Features Driving the Scenario Difference")

st.dataframe(
    shap_comparison.sort_values(
        "Absolute Change",
        ascending=False
    ).round(4),
    use_container_width=True
)

# 7. Financial exposure comparison
st.divider()

st.subheader("7. Financial Exposure Scenario")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Original Risk-Weighted Balance",
    f"UGX {original_exposure:,.0f}"
)

c2.metric(
    "Simulated Risk-Weighted Balance",
    f"UGX {scenario_exposure:,.0f}"
)

c3.metric(
    "Difference",
    f"UGX {exposure_change:+,.0f}"
)

st.caption(
    "Outstanding balance is held constant in this "
    "simulation. Risk-weighted balance is an exposure "
    "proxy, not expected loss or guaranteed savings."
)

# 8. Export scenario
st.divider()

st.subheader("8. Export Scenario Assessment")

report = pd.DataFrame([{
    "customer_id": customer_id,
    "scenario_name": scenario_name,
    "original_probability": original_risk,
    "simulated_probability": scenario_risk,
    "probability_change_pp": risk_change * 100,
    "original_segment": original_segment,
    "simulated_segment": scenario_segment,
    "outstanding_balance": balance,
    "original_exposure": original_exposure,
    "simulated_exposure": scenario_exposure,
    "exposure_change": exposure_change,
    "modified_features": ", ".join(changed.index),
    "scenario_type": "Hypothetical model sensitivity"
}])

c1, c2, c3 = st.columns(3)

with c1:

    st.download_button(
        "Download Scenario Summary",
        data=report.to_csv(index=False),
        file_name="scenario_assessment.csv",
        mime="text/csv"
    )

with c2:

    st.download_button(
        "Download Feature Comparison",
        data=profile.to_csv(),
        file_name="scenario_features.csv",
        mime="text/csv"
    )

with c3:

    st.download_button(
        "Download SHAP Comparison",
        data=shap_comparison.to_csv(),
        file_name="scenario_shap.csv",
        mime="text/csv"
    )

st.warning(
    "Research prototype. Hypothetical changes do not "
    "establish causal effects or intervention effectiveness. "
    "Independent validation and human review are required."
)
