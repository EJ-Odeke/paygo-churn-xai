import os as _os; from pathlib import Path as _P; _os.chdir(_P(__file__).resolve().parent.parent)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import joblib
import shap
import json

from pathlib import Path

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="ðŸŽ¯",
    layout="wide"
)

from branding import apply_branding
apply_branding()


BASE = Path(__file__).resolve().parent.parent

# Load model, configuration and customer data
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
    return pd.read_csv(BASE / "data/model_data.csv")


model, config, explainer = load_model()
df = load_data()

features = config["features"]
threshold = config["threshold"]

# Page header
st.title("ðŸŽ¯ Customer Churn Prediction")

st.markdown(
    "Assess individual customer churn risk, understand "
    "prediction drivers and explore retention opportunities."
)

st.caption("XGBoost | TreeSHAP | Individual Risk Assessment")

st.divider()

# Customer selection
st.subheader("1. Select Customer")

customer_id = st.selectbox(
    "Customer ID",
    options=df["customer_id"].unique(),
    index=None,
    placeholder="Search or select a customer"
)

if customer_id is None:
    st.info("Select a customer to generate a churn assessment.")
    st.stop()

customer = df.loc[
    df["customer_id"] == customer_id
].iloc[[0]].copy()

X = customer[features].copy()

# Customer profile
st.subheader("2. Customer Profile")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Repayment Rate",
    f"{customer['repayment_rate'].iloc[0]:.1f}%"
)

c2.metric(
    "Contact Intensity",
    f"{customer['contact_intensity'].iloc[0]:.2f}"
)

c3.metric(
    "Outstanding Balance",
    f"UGX {customer['outstanding_balance'].iloc[0]:,.0f}"
)

c4.metric(
    "Recent Payments",
    f"UGX {customer['payment_3m'].iloc[0]:,.0f}"
)

# Optional scenario analysis
with st.expander("Explore What-If Scenarios"):

    st.caption(
        "Adjust model inputs to explore prediction sensitivity. "
        "Changes are hypothetical and do not update customer records."
    )

    editable = st.data_editor(
        X.T.rename(
            columns={X.index[0]: "Value"}
        ),
        use_container_width=True,
        num_rows="fixed"
    )

    X = editable.T[features].astype(float)

# Generate churn probability
risk = float(model.predict_proba(X)[0, 1])

if risk >= config["segments"]["high"]:
    segment = "High"
    color = "#DC2626"
elif risk >= config["segments"]["low"]:
    segment = "Medium"
    color = "#F59E0B"
else:
    segment = "Low"
    color = "#16A34A"

flag = risk >= threshold

st.divider()

# Prediction results
st.subheader("3. Churn Risk Assessment")

left, right = st.columns([1, 2])

with left:

    st.markdown(
        f"""
        <div style="
            border: 2px solid {color};
            border-radius: 15px;
            padding: 25px;
            text-align: center;">
            <p>Predicted Churn Probability</p>
            <h1 style="color:{color};font-size:55px;">
                {risk:.1%}
            </h1>
            <h3 style="color:{color};">
                {segment} Risk
            </h3>
        </div>
        """,
        unsafe_allow_html=True
    )

with right:

    st.metric("Risk Segment", segment)

    st.metric(
        "Intervention Flag",
        "Yes" if flag else "No"
    )

    st.metric(
        "Classification Threshold",
        f"{threshold:.0%}"
    )

    if flag:
        st.warning(
            "Customer exceeds the model's intervention threshold."
        )
    else:
        st.success(
            "Customer is below the intervention threshold."
        )

# Calculate SHAP using the same prediction pipeline
prep = model.named_steps["prep"]

X_transformed = pd.DataFrame(
    prep.transform(X),
    columns=prep.get_feature_names_out()
)

X_transformed.columns = (
    X_transformed.columns.str.replace(
        "imp__", "", regex=False
    )
)

sv = explainer(X_transformed)

contributions = pd.DataFrame({
    "Feature": X_transformed.columns,
    "Value": X_transformed.iloc[0].values,
    "SHAP": sv.values[0]
})

contributions["Importance"] = (
    contributions["SHAP"].abs()
)

contributions["Direction"] = np.where(
    contributions["SHAP"] > 0,
    "Increases risk",
    "Reduces risk"
)

contributions = contributions.sort_values(
    "Importance", ascending=False
)

st.divider()

# Explain individual predictions
st.subheader("4. Why Is This Customer at Risk?")

left, right = st.columns(2)

with left:

    st.markdown("#### Factors Increasing Risk")

    positive = contributions[
        contributions["SHAP"] > 0
    ].head(5)

    for _, row in positive.iterrows():

        name = row["Feature"].replace("_", " ").title()

        st.error(
            f"**{name}**\n\n"
            f"Value: {row['Value']:,.2f} | "
            f"SHAP: +{row['SHAP']:.3f}"
        )

with right:

    st.markdown("#### Factors Reducing Risk")

    negative = contributions[
        contributions["SHAP"] < 0
    ].head(5)

    for _, row in negative.iterrows():

        name = row["Feature"].replace("_", " ").title()

        st.success(
            f"**{name}**\n\n"
            f"Value: {row['Value']:,.2f} | "
            f"SHAP: {row['SHAP']:.3f}"
        )

# Interactive SHAP contribution chart
st.subheader("5. Individual Feature Contributions")

top = contributions.head(10).sort_values("SHAP").copy()

top["Feature"] = (
    top["Feature"].str.replace("_", " ").str.title()
)

fig = px.bar(
    top,
    x="SHAP",
    y="Feature",
    orientation="h",
    color="Direction",
    color_discrete_map={
        "Increases risk": "#DC2626",
        "Reduces risk": "#16A34A"
    },
    hover_data=["Value"]
)

fig.add_vline(x=0, line_color="grey")

fig.update_layout(
    height=450,
    xaxis_title="SHAP Contribution (Log-Odds)",
    yaxis_title="",
    legend_title=""
)

st.plotly_chart(fig, use_container_width=True)

# SHAP waterfall explanation
st.subheader("6. SHAP Waterfall Explanation")

shap.plots.waterfall(
    sv[0],
    max_display=10,
    show=False
)

fig = plt.gcf()
fig.set_size_inches(10, 5)

st.pyplot(fig, bbox_inches="tight")
plt.close(fig)

st.caption(
    "Positive SHAP values increase predicted churn log-odds; "
    "negative values reduce them. SHAP explains model behaviour, "
    "not causal relationships."
)

# Suggested retention actions
st.divider()
st.subheader("7. Suggested Retention Actions")

actions = {
    "repayment_rate":
        "Review repayment difficulties and suitable payment arrangements.",

    "contact_intensity":
        "Review customer engagement and initiate targeted outreach.",

    "service_issue_rate":
        "Investigate and resolve outstanding customer service issues.",

    "repossession_tickets":
        "Review repossession history and recovery options.",

    "payment_3m":
        "Review recent payment behaviour and affordability.",

    "outbound_calls":
        "Assess previous outreach and customer responsiveness.",

    "volatility_3m":
        "Investigate irregular payment patterns."
}

recommendations = [
    actions[f]
    for f in positive["Feature"]
    if f in actions
]

if recommendations:
    for action in recommendations:
        st.write(f"â€¢ {action}")
else:
    st.write("Review the customer profile before selecting an intervention.")

st.caption(
    "Suggested actions are rule-based and require human review. "
    "Their effectiveness has not been established."
)

# Detailed explanation table
with st.expander("View All Feature Contributions"):

    st.dataframe(
        contributions.round(4),
        use_container_width=True,
        hide_index=True
    )

st.divider()

st.warning(
    "Research prototype: predictions use the full-data refitted "
    "model. Independent validation is required before operational use. "
    "Existing customer scores are in-sample demonstrations."
)
