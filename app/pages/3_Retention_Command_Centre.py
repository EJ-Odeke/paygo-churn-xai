import os as _os; from pathlib import Path as _P; _os.chdir(_P(__file__).resolve().parent.parent)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import json

from pathlib import Path

st.set_page_config(
    page_title="Retention Command Centre",
    page_icon="ðŸŽ¯",
    layout="wide"
)

from branding import apply_branding
apply_branding()


BASE = Path(__file__).resolve().parent.parent

# Load model and score customers
@st.cache_resource
def load_model():
    model = joblib.load(
        BASE / "models/model_xgboost_deployment.joblib"
    )

    with open(BASE / "models/model_config.json") as f:
        config = json.load(f)

    return model, config


@st.cache_data
def load_population(_model, config):
    df = pd.read_csv(BASE / "data/model_data.csv")

    df["risk"] = _model.predict_proba(
        df[config["features"]]
    )[:, 1]

    df["segment"] = pd.cut(
        df["risk"],
        [0, config["segments"]["low"],
         config["segments"]["high"], np.inf],
        labels=["Low", "Medium", "High"],
        right=False
    )

    df["balance_at_risk"] = (
        df["risk"] * df["outstanding_balance"]
    )

    return df


model, config = load_model()
df = load_population(model, config)

st.title("Retention Command Centre")

st.markdown(
    "Plan targeted retention campaigns, allocate intervention "
    "resources and prioritise financial exposure."
)

st.caption("Customer Retention | Campaign Planning | Decision Support")

st.divider()

# 1. Campaign settings
with st.sidebar:

    st.header("Campaign Settings")

    segments = st.multiselect(
        "Target Risk Segments",
        ["Low", "Medium", "High"],
        default=["Medium", "High"]
    )

    strategy = st.selectbox(
        "Prioritisation Strategy",
        [
            "Risk-weighted balance",
            "Highest churn probability",
            "Highest outstanding balance"
        ]
    )

    capacity = st.slider(
        "Campaign Capacity (%)",
        1, 100, 20
    )

    cost = st.number_input(
        "Intervention Cost per Customer (UGX)",
        min_value=0,
        value=5000,
        step=1000
    )

    budget = st.number_input(
        "Campaign Budget (UGX)",
        min_value=0,
        value=5000000,
        step=100000
    )

    effectiveness = st.slider(
        "Assumed Retention Success Rate (%)",
        0, 100, 10
    ) / 100

    recovery = st.slider(
        "Assumed Recoverable Balance (%)",
        0, 100, 50
    ) / 100

# 2. Identify eligible customers
eligible = df[df["segment"].isin(segments)].copy()

if eligible.empty:
    st.warning("Select at least one populated risk segment.")
    st.stop()

ranking = {
    "Risk-weighted balance": "balance_at_risk",
    "Highest churn probability": "risk",
    "Highest outstanding balance": "outstanding_balance"
}

eligible = eligible.sort_values(
    ranking[strategy], ascending=False
)

capacity_n = int(len(eligible) * capacity / 100)

budget_n = (
    int(budget // cost) if cost > 0
    else len(eligible)
)

target_n = min(capacity_n, budget_n)

target = eligible.head(target_n).copy()

# 3. Campaign estimates
campaign_cost = len(target) * cost
expected_churners = target["risk"].sum()
expected_retained = expected_churners * effectiveness

exposure = target["balance_at_risk"].sum()

potential_recovery = exposure * effectiveness * recovery
net_value = potential_recovery - campaign_cost

st.subheader("Campaign Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Eligible Customers", f"{len(eligible):,}")
c2.metric("Customers to Contact", f"{len(target):,}")
c3.metric("Estimated At-Risk Customers", f"{expected_churners:,.0f}")
c4.metric("Campaign Cost", f"UGX {campaign_cost:,.0f}")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Risk-Weighted Balance", f"UGX {exposure/1e6:,.1f}M")
c2.metric("Potential Customers Retained", f"{expected_retained:,.0f}")
c3.metric("Potential Recovery", f"UGX {potential_recovery/1e6:,.1f}M")
c4.metric("Scenario Net Value", f"UGX {net_value/1e6:,.1f}M")

st.caption(
    "Scenario estimates depend on assumed intervention success, "
    "recoverability and model probabilities. They are not "
    "validated financial forecasts."
)

if target.empty:
    st.warning("Campaign capacity or budget is insufficient.")
    st.stop()

# 4. Campaign composition
st.divider()
st.subheader("Campaign Composition")

summary = target.groupby(
    "segment", observed=True
).agg(
    customers=("risk", "size"),
    average_risk=("risk", "mean"),
    balance_at_risk=("balance_at_risk", "sum")
).reset_index()

colors = {
    "Low": "#16A34A",
    "Medium": "#F59E0B",
    "High": "#DC2626"
}

left, right = st.columns(2)

with left:
    fig = px.pie(
        summary,
        names="segment",
        values="customers",
        hole=0.6,
        color="segment",
        color_discrete_map=colors,
        title="Target Customers by Risk Segment"
    )

    st.plotly_chart(fig, use_container_width=True)

with right:
    fig = px.bar(
        summary,
        x="segment",
        y="balance_at_risk",
        color="segment",
        color_discrete_map=colors,
        title="Targeted Financial Exposure",
        text_auto=".3s"
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title="Risk Segment",
        yaxis_title="Risk-Weighted Balance (UGX)"
    )

    st.plotly_chart(fig, use_container_width=True)

# 5. Historical targeting effectiveness
st.divider()
st.subheader("Historical Campaign Effectiveness")

gains = pd.read_csv(
    BASE / "results/table_gains_lift.csv"
)

fig = px.line(
    gains,
    x="Contact top (%)",
    y="Churners reached (%)",
    color="Model",
    markers=True,
    title="Churners Reached by Campaign Capacity"
)

fig.add_scatter(
    x=[0, 50],
    y=[0, 50],
    mode="lines",
    name="Random targeting",
    line=dict(dash="dash", color="grey")
)

fig.update_layout(
    xaxis_title="Customers Contacted (%)",
    yaxis_title="Actual Churners Reached (%)"
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Historical held-out test results for risk-ranked targeting. "
    "Reaching churners does not mean successfully retaining them."
)

# 6. Suggested intervention categories
st.divider()
st.subheader("Suggested Intervention Categories")

conditions = [
    target["repossession_tickets"] > 0,
    target["service_issue_rate"] > 0,
    target["repayment_rate"] < 30,
    target["contact_intensity"] < 3
]

actions = [
    "Review repossession and recovery options",
    "Investigate customer service issues",
    "Assess repayment difficulties",
    "Initiate customer engagement"
]

target["suggested_action"] = np.select(
    conditions,
    actions,
    default="General retention assessment"
)

action_summary = (
    target["suggested_action"]
    .value_counts()
    .rename_axis("Action")
    .reset_index(name="Customers")
)

fig = px.bar(
    action_summary.sort_values("Customers"),
    x="Customers",
    y="Action",
    orientation="h",
    title="Proposed Intervention Workload"
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Intervention categories use illustrative business rules, "
    "not causal SHAP findings or validated treatment policies."
)

# 7. Customer priority list
st.divider()
st.subheader("Campaign Priority List")

target.insert(0, "priority", range(1, len(target) + 1))

columns = [
    "priority",
    "customer_id",
    "risk",
    "segment",
    "repayment_rate",
    "contact_intensity",
    "outstanding_balance",
    "balance_at_risk",
    "suggested_action"
]

view = target[columns].copy()
view["risk"] *= 100

st.dataframe(
    view,
    hide_index=True,
    use_container_width=True,
    height=450,
    column_config={
        "priority": "Priority",
        "customer_id": "Customer ID",
        "risk": st.column_config.ProgressColumn(
            "Churn Probability",
            min_value=0,
            max_value=100,
            format="%.1f%%"
        ),
        "segment": "Risk Segment",
        "repayment_rate": st.column_config.NumberColumn(
            "Repayment Rate",
            format="%.1f%%"
        ),
        "outstanding_balance": "Outstanding Balance (UGX)",
        "balance_at_risk": "Risk-Weighted Balance (UGX)",
        "suggested_action": "Suggested Intervention"
    }
)

# Open customer SHAP explanation
selected = st.selectbox(
    "Select customer for detailed risk assessment",
    target["customer_id"].unique()
)

if st.button("View Customer SHAP Explanation", type="primary"):
    st.session_state["selected_customer_id"] = selected
    st.switch_page("pages/1_Customer_Prediction.py")

# Export campaign list
st.download_button(
    "Download Campaign Priority List",
    data=target[columns].to_csv(index=False),
    file_name="retention_campaign.csv",
    mime="text/csv"
)

st.warning(
    "Research prototype. Customer scores are in-sample predictions. "
    "Campaign assumptions require independent validation and "
    "human review before operational use."
)
