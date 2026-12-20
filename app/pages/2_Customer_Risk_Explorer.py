import os as _os; from pathlib import Path as _P; _os.chdir(_P(__file__).resolve().parent.parent)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import json

from pathlib import Path

st.set_page_config(
    page_title="Customer Risk Explorer",
    page_icon="ðŸ”",
    layout="wide"
)

from branding import apply_branding
apply_branding()


BASE = Path(__file__).resolve().parent.parent

# Load trained model
@st.cache_resource
def load_model():
    model = joblib.load(
        BASE / "models/model_xgboost_deployment.joblib"
    )

    with open(BASE / "models/model_config.json") as f:
        config = json.load(f)

    return model, config


model, config = load_model()

# Score the customer population
@st.cache_data
def score_population(_model, config):

    df = pd.read_csv(BASE / "data/model_data.csv")

    df["churn_risk"] = _model.predict_proba(
        df[config["features"]]
    )[:, 1]

    df["segment"] = pd.cut(
        df["churn_risk"],
        [
            0,
            config["segments"]["low"],
            config["segments"]["high"],
            np.inf
        ],
        labels=["Low", "Medium", "High"],
        right=False
    )

    df["intervention_flag"] = (
        df["churn_risk"] >= config["threshold"]
    )

    df["balance_at_risk"] = (
        df["churn_risk"] * df["outstanding_balance"]
    )

    return df


df = score_population(model, config)

# Header
st.title("ðŸ” Customer Risk Explorer")

st.markdown(
    "Explore customer churn probabilities, identify vulnerable "
    "customers and prioritise potential retention interventions."
)

st.caption("Full customer population | XGBoost deployment candidate")

st.divider()

# Filters
with st.sidebar:

    st.header("Customer Filters")

    search = st.text_input(
        "Search Customer ID"
    )

    segments = st.multiselect(
        "Risk Segment",
        ["Low", "Medium", "High"],
        default=["Low", "Medium", "High"]
    )

    risk_range = st.slider(
        "Churn Probability (%)",
        0, 100, (0, 100)
    )

    min_balance = st.number_input(
        "Minimum Outstanding Balance (UGX)",
        min_value=0,
        value=0,
        step=10000
    )

    flagged_only = st.checkbox(
        "Intervention Candidates Only"
    )

    sort_by = st.selectbox(
        "Rank Customers By",
        [
            "churn_risk",
            "balance_at_risk",
            "outstanding_balance",
            "repayment_rate"
        ],
        format_func=lambda x: x.replace("_", " ").title()
    )

    ascending = st.checkbox("Ascending Order")

# Apply filters
filtered = df[
    df["segment"].isin(segments)
    & df["churn_risk"].between(
        risk_range[0] / 100,
        risk_range[1] / 100
    )
    & (df["outstanding_balance"] >= min_balance)
].copy()

if search:
    filtered = filtered[
        filtered["customer_id"].astype(str).str.contains(
            search, case=False, regex=False
        )
    ]

if flagged_only:
    filtered = filtered[
        filtered["intervention_flag"]
    ]

filtered = filtered.sort_values(
    sort_by, ascending=ascending
)

# Filtered population KPIs
st.subheader("Customer Portfolio Summary")

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric(
    "Selected Customers",
    f"{len(filtered):,}"
)

c2.metric(
    "High Risk",
    f"{(filtered['segment'] == 'High').sum():,}"
)

c3.metric(
    "Average Churn Risk",
    f"{filtered['churn_risk'].mean():.1%}"
    if len(filtered) else "N/A"
)

c4.metric(
    "Intervention Candidates",
    f"{filtered['intervention_flag'].sum():,}"
)

c5.metric(
    "Risk-Weighted Balance",
    f"UGX {filtered['balance_at_risk'].sum()/1e6:,.1f}M"
)

if filtered.empty:
    st.warning("No customers match the selected filters.")
    st.stop()

st.divider()

# Interactive portfolio charts
left, right = st.columns(2)

colors = {
    "Low": "#16A34A",
    "Medium": "#F59E0B",
    "High": "#DC2626"
}

with left:

    fig = px.histogram(
        filtered,
        x="churn_risk",
        color="segment",
        nbins=30,
        color_discrete_map=colors,
        title="Predicted Churn Risk Distribution"
    )

    fig.update_xaxes(tickformat=".0%")

    fig.update_layout(
        xaxis_title="Churn Probability",
        yaxis_title="Customers",
        legend_title="Risk Segment"
    )

    st.plotly_chart(fig, use_container_width=True)

with right:

    summary = filtered.groupby(
        "segment", observed=True
    )["balance_at_risk"].sum().reset_index()

    fig = px.bar(
        summary,
        x="segment",
        y="balance_at_risk",
        color="segment",
        color_discrete_map=colors,
        title="Financial Exposure by Risk Segment",
        text_auto=".3s"
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title="Risk Segment",
        yaxis_title="Risk-Weighted Balance (UGX)"
    )

    st.plotly_chart(fig, use_container_width=True)

# Customer risk database
st.divider()
st.subheader("Customer Risk Database")

columns = [
    "customer_id",
    "churn_risk",
    "segment",
    "repayment_rate",
    "contact_intensity",
    "outstanding_balance",
    "balance_at_risk",
    "intervention_flag"
]

view = filtered[columns].copy()

view["churn_risk"] *= 100

st.caption(f"Showing {len(view):,} matching customers")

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

        "repayment_rate": st.column_config.NumberColumn(
            "Repayment Rate",
            format="%.1f%%"
        ),

        "contact_intensity": st.column_config.NumberColumn(
            "Contact Intensity",
            format="%.2f"
        ),

        "outstanding_balance": st.column_config.NumberColumn(
            "Outstanding Balance (UGX)",
            format="%,.0f"
        ),

        "balance_at_risk": st.column_config.NumberColumn(
            "Balance at Risk (UGX)",
            format="%,.0f"
        ),

        "intervention_flag": "Intervention Flag"
    }
)

# Open individual customer assessment
st.subheader("Individual Customer Assessment")

selected = st.selectbox(
    "Select a customer for detailed SHAP analysis",
    filtered["customer_id"].unique()
)

if st.button("View Customer SHAP Explanation", type="primary"):

    st.session_state["selected_customer_id"] = selected

    st.switch_page(
        "pages/1_Customer_Prediction.py"
    )

# Export filtered customers
st.divider()

st.download_button(
    label="Download Filtered Customer List",
    data=filtered[columns].to_csv(index=False),
    file_name="customer_risk_export.csv",
    mime="text/csv"
)

st.caption(
    "Risk-weighted outstanding balance is an exposure proxy, "
    "not confirmed financial loss."
)

st.warning(
    "Research prototype. Population scores are in-sample predictions "
    "from the full-data refitted model. Customer-level information "
    "must remain confidential."
)
