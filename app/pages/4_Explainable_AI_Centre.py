import os as _os; from pathlib import Path as _P; _os.chdir(_P(__file__).resolve().parent.parent)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path

st.set_page_config(
    page_title="Explainable AI Centre",
    page_icon="ðŸ§ ",
    layout="wide"
)

from branding import apply_branding
apply_branding()


BASE = Path(__file__).resolve().parent.parent
RESULTS = BASE / "results"
ASSETS = BASE / "assets"

@st.cache_data
def load_table(name):
    return pd.read_csv(RESULTS / name, index_col=0)

# Load explainability results
imp = load_table("table_shap_importance.csv")
agreement = load_table("table_explanation_agreement.csv")
faith = load_table("table_shap_faithfulness.csv")
stability = load_table("table_shap_stability.csv")
compact = load_table("table_shap_compactness.csv")
plausibility = load_table("table_shap_plausibility.csv")

imp = imp.sort_values("mean_abs_shap", ascending=False)

# Header
st.title("ðŸ§  Explainable AI Centre")

st.markdown(
    "Understand how XGBoost generates churn predictions "
    "and assess the quality of its explanations."
)

st.caption(
    "TreeSHAP | Explanation Validation | Model Transparency"
)

st.divider()

# Explainability indicators
cumulative = imp["share_%"].cumsum()
k80 = int((cumulative < 80).sum() + 1)

correlation = agreement[
    ["SHAP", "Permutation", "LR_abs_coef"]
].corr(method="spearman")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Leading Churn Driver",
    imp.index[0].replace("_", " ").title()
)

c2.metric(
    "Explanation Stability",
    f"{stability['cosine'].mean():.4f}"
)

c3.metric(
    "SHAPâ€“Permutation Agreement",
    f"{correlation.loc['SHAP', 'Permutation']:.3f}"
)

c4.metric(
    "Features Explaining 80%",
    k80
)

st.divider()

# Explainability dimensions
tabs = st.tabs([
    "Global Importance",
    "Agreement",
    "Faithfulness",
    "Stability",
    "Compactness",
    "Plausibility"
])

# 1. Global feature importance
with tabs[0]:

    st.subheader("Global Feature Importance")

    st.write(
        "Mean absolute SHAP values measure the average "
        "magnitude of each feature's contribution to predictions."
    )

    n = st.slider(
        "Number of features to display",
        5, len(imp), 10
    )

    top = imp.head(n).reset_index()
    top = top.rename(columns={top.columns[0]: "Feature"})

    top["Feature"] = (
        top["Feature"].str.replace("_", " ").str.title()
    )

    fig = px.bar(
        top.sort_values("mean_abs_shap"),
        x="mean_abs_shap",
        y="Feature",
        orientation="h",
        color="share_%",
        color_continuous_scale="Blues",
        hover_data=["share_%"],
        title="Global SHAP Feature Importance"
    )

    fig.update_layout(
        height=500,
        xaxis_title="Mean Absolute SHAP Value",
        yaxis_title="",
        coloraxis_colorbar_title="Share (%)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        f"The three leading features account for "
        f"{imp['share_%'].head(3).sum():.1f}% "
        "of total absolute SHAP attribution."
    )

    st.subheader("Feature Direction and Distribution")

    st.image(
        str(ASSETS / "fig_shap_beeswarm.png"),
        use_container_width=True
    )

    st.caption(
        "Positive SHAP values increase predicted churn "
        "log-odds; negative values reduce them."
    )

    st.subheader("Feature Dependence")

    st.image(
        str(ASSETS / "fig_shap_dependence.png"),
        use_container_width=True
    )

    with st.expander("View Complete Feature Importance"):
        st.dataframe(imp.round(4), use_container_width=True)

# 2. Agreement
with tabs[1]:

    st.subheader("Explanation Agreement")

    st.write(
        "Compare SHAP feature rankings with permutation "
        "importance and Logistic Regression coefficients."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "SHAP vs Permutation",
        f"{correlation.loc['SHAP', 'Permutation']:.3f}"
    )

    c2.metric(
        "SHAP vs Logistic Regression",
        f"{correlation.loc['SHAP', 'LR_abs_coef']:.3f}"
    )

    c3.metric(
        "Permutation vs Logistic Regression",
        f"{correlation.loc['Permutation', 'LR_abs_coef']:.3f}"
    )

    fig = px.imshow(
        correlation,
        text_auto=".3f",
        color_continuous_scale="Blues",
        zmin=-1,
        zmax=1,
        title="Spearman Rank Correlation"
    )

    st.plotly_chart(fig, use_container_width=True)

    ranks = agreement[
        ["SHAP_rank", "Permutation_rank", "LR_abs_coef_rank"]
    ].copy()

    ranks = ranks.sort_values("SHAP_rank").head(10)

    fig = px.bar(
        ranks,
        barmode="group",
        title="Top Feature Ranking Comparison"
    )

    fig.update_layout(
        xaxis_title="Feature",
        yaxis_title="Importance Rank",
        legend_title="Method"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "A lower numerical rank indicates greater importance. "
        "Agreement supports consistency but does not prove causality."
    )

    st.dataframe(agreement.round(4), use_container_width=True)

# 3. Faithfulness
with tabs[2]:

    st.subheader("Explanation Faithfulness")

    st.write(
        "Faithfulness assesses whether features identified "
        "as important actually influence model predictions."
    )

    # Restore the feature count column if saved as index
    if "Features removed" not in faith.columns:
        faith = faith.reset_index()

    if "Features removed" not in faith.columns:
        faith["Features removed"] = np.arange(len(faith))

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=faith["Features removed"],
        y=faith["SHAP order"],
        mode="lines+markers",
        name="SHAP-ranked removal",
        line=dict(color="#DC2626", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=faith["Features removed"],
        y=faith["Random order"],
        mode="lines+markers",
        name="Random removal",
        line=dict(color="#64748B", dash="dash")
    ))

    fig.update_layout(
        title="Model Performance After Feature Removal",
        xaxis_title="Number of Features Removed",
        yaxis_title="ROC-AUC",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "SHAP Deletion AUC",
        "0.544"
    )

    c2.metric(
        "Random Deletion AUC",
        "0.792"
    )

    c3.metric(
        "Local Faithfulness",
        "91.1%"
    )

    st.success(
        "Removing SHAP-ranked features reduced model "
        "discrimination faster than random feature removal."
    )

    st.caption(
        "Local faithfulness is the proportion of customers "
        "for whom removing the three leading SHAP features "
        "changed predicted risk more than random removal. "
        "Median replacement can create unrealistic profiles."
    )

    st.dataframe(faith.round(4), use_container_width=True)

# 4. Stability
with tabs[3]:

    st.subheader("Explanation Stability")

    st.write(
        "Assess whether feature explanations remain consistent "
        "when the model is retrained on bootstrap samples."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Global Cosine Similarity",
        f"{stability['cosine'].mean():.4f}"
    )

    c2.metric(
        "Mean Rank Correlation",
        f"{stability['spearman'].mean():.3f}"
    )

    c3.metric(
        "Bootstrap Refits",
        len(stability)
    )

    stable = stability.reset_index()
    stable = stable.rename(
        columns={stable.columns[0]: "Refit"}
    )

    fig = px.line(
        stable,
        x="Refit",
        y=["cosine", "spearman"],
        markers=True,
        title="Explanation Consistency Across Model Refits"
    )

    fig.update_layout(
        yaxis_title="Similarity",
        legend_title="Metric"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.success(
        "The leading three features remained unchanged "
        "across all ten bootstrap refits."
    )

    st.dataframe(stability.round(4), use_container_width=True)

    st.caption(
        "Bootstrap stability measures robustness to training "
        "sample variation, not future changes in customer behaviour."
    )

# 5. Compactness
with tabs[4]:

    st.subheader("Explanation Compactness")

    st.write(
        "Determine how many features are needed to communicate "
        "most of the model's explanation."
    )

    k90 = int((cumulative < 90).sum() + 1)

    c1, c2, c3 = st.columns(3)

    c1.metric("Features for 80% Attribution", k80)
    c2.metric("Features for 90% Attribution", k90)
    c3.metric("Median Local Features", "5")

    left, right = st.columns(2)

    with left:

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=np.arange(1, len(imp) + 1),
            y=cumulative,
            mode="lines+markers"
        ))

        fig.add_hline(
            y=80,
            line_dash="dash",
            annotation_text="80%"
        )

        fig.add_hline(
            y=90,
            line_dash="dot",
            annotation_text="90%"
        )

        fig.update_layout(
            title="Cumulative Global SHAP Attribution",
            xaxis_title="Number of Features",
            yaxis_title="Cumulative Attribution (%)"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        local = compact.reset_index()
        local = local.rename(
            columns={local.columns[0]: "Features"}
        )

        fig = px.bar(
            local,
            x="Features",
            y="Customers",
            title="Local Explanation Complexity"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Compact explanations support concise customer "
        "risk assessments for retention teams."
    )

    st.caption(
        "Attribution coverage is not equivalent to "
        "predictive accuracy or feature sufficiency."
    )

# 6. Plausibility
with tabs[5]:

    st.subheader("Explanation Plausibility")

    st.write(
        "Compare SHAP directions with exploratory data "
        "analysis and Logistic Regression coefficients."
    )

    judged = plausibility[
        plausibility["shap_share_%"] >= 1
    ]

    directions = judged[["SHAP", "EDA", "LR"]]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Important Features Assessed",
        len(judged)
    )

    c2.metric(
        "SHAPâ€“LR Direction Agreement",
        f"{(judged['SHAP'] == judged['LR']).sum()}/{len(judged)}"
    )

    c3.metric(
        "SHAPâ€“EDA Direction Agreement",
        f"{(judged['SHAP'] == judged['EDA']).sum()}/{len(judged)}"
    )

    fig = px.imshow(
        directions,
        text_auto=True,
        color_continuous_scale=[
            [0, "#16A34A"],
            [0.5, "#E5E7EB"],
            [1, "#DC2626"]
        ],
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Feature Direction Agreement"
    )

    fig.update_layout(
        height=600,
        coloraxis_showscale=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "-1 = negative association; +1 = positive association; "
        "0 = no measured direction."
    )

    st.subheader("Features Requiring Further Investigation")

    disagreements = judged[
        judged["SHAP"] != judged["EDA"]
    ]

    st.dataframe(
        disagreements.round(4),
        use_container_width=True
    )

    st.info(
        "Differences between marginal EDA associations "
        "and model explanations may reflect interactions, "
        "confounding or nonlinear relationships."
    )

# Individual explanation navigation
st.divider()

st.subheader("Individual Customer Explainability")

st.write(
    "Explore the actual SHAP contributions behind "
    "a selected customer's churn probability."
)

if st.button("Open Customer Risk Assessment", type="primary"):
    st.switch_page("pages/1_Customer_Prediction.py")

st.warning(
    "SHAP explains model behaviour rather than causal effects. "
    "Temporal validity of customer engagement and ticket "
    "features must be verified before operational deployment."
)
