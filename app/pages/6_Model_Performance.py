import os as _os; from pathlib import Path as _P; _os.chdir(_P(__file__).resolve().parent.parent)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path

st.set_page_config(
    page_title="Model Performance",
    page_icon="ðŸ“Š",
    layout="wide"
)

from branding import apply_branding
apply_branding()


BASE = Path(__file__).resolve().parent.parent
RESULTS = BASE / "results"
ASSETS = BASE / "assets"


# Load research results
@st.cache_data
def load_table(filename):
    path = RESULTS / filename

    if path.exists():
        return pd.read_csv(path, index_col=0)

    return None


def show_figure(filename, caption=None):
    path = ASSETS / filename

    if path.exists():
        st.image(str(path), use_container_width=True)

        if caption:
            st.caption(caption)

    else:
        st.warning(f"Figure not available: {filename}")


performance = load_table("table_test_results.csv")

# Header
st.title("ðŸ“Š Model Performance Centre")

st.markdown(
    "Evaluate predictive accuracy, discrimination, "
    "calibration and business decision-making utility."
)

st.caption(
    "Held-Out Test Evaluation | XGBoost | Research Validation"
)

st.divider()

# Reported held-out confusion matrix
TP = 2581
TN = 1766
FP = 303
FN = 406

N = TP + TN + FP + FN

accuracy = (TP + TN) / N
precision = TP / (TP + FP)
recall = TP / (TP + FN)
specificity = TN / (TN + FP)
f1 = 2 * precision * recall / (precision + recall)

# Executive performance indicators
st.subheader("Held-Out Test Performance")

c1, c2, c3, c4 = st.columns(4)

c1.metric("ROC-AUC", "0.931")
c2.metric("Accuracy", f"{accuracy:.1%}")
c3.metric("Precision", f"{precision:.1%}")
c4.metric("Recall", f"{recall:.1%}")

c1, c2, c3, c4 = st.columns(4)

c1.metric("F1 Score", f"{f1:.3f}")
c2.metric("Average Precision", "0.955")
c3.metric("Brier Score", "0.102")
c4.metric("Test Customers", f"{N:,}")

st.caption(
    "Reported XGBoost held-out results at the selected "
    "classification threshold of 0.45."
)

st.divider()

tabs = st.tabs([
    "Model Comparison",
    "Classification",
    "Calibration",
    "Gains & Lift",
    "Decision Utility",
    "Validation & Limitations"
])

# 1. Model comparison
with tabs[0]:

    st.subheader("Predictive Model Comparison")

    if performance is not None:

        st.dataframe(
            performance,
            use_container_width=True
        )

        # Extract point estimates from formatted results
        numeric = performance.copy()

        for col in numeric.columns:

            numeric[col] = pd.to_numeric(
                numeric[col].astype(str).str.extract(
                    r"([-+]?\d*\.?\d+)"
                )[0],
                errors="coerce"
            )

        selected_metrics = [
            c for c in [
                "roc_auc",
                "average_precision",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "f1_score"
            ]
            if c in numeric.columns
        ]

        if selected_metrics:

            chart_data = numeric[
                selected_metrics
            ].reset_index()

            chart_data = chart_data.rename(
                columns={chart_data.columns[0]: "Model"}
            )

            chart_data = chart_data.melt(
                id_vars="Model",
                var_name="Metric",
                value_name="Score"
            ).dropna()

            chart_data["Metric"] = (
                chart_data["Metric"]
                .str.replace("_", " ")
                .str.title()
            )

            fig = px.bar(
                chart_data,
                x="Metric",
                y="Score",
                color="Model",
                barmode="group",
                title="Model Performance Comparison",
                text_auto=".3f"
            )

            fig.update_layout(
                height=500,
                yaxis_title="Performance Score"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:
        st.warning(
            "Model comparison table is unavailable."
        )

    st.info(
        "XGBoost was selected as the final research model. "
        "The full-data refitted deployment candidate has "
        "not been independently evaluated."
    )

# 2. Classification performance
with tabs[1]:

    st.subheader("Classification Performance")

    left, right = st.columns([1.2, 1])

    with left:

        matrix = np.array([
            [TN, FP],
            [FN, TP]
        ])

        fig = px.imshow(
            matrix,
            x=["Predicted Non-Churn", "Predicted Churn"],
            y=["Actual Non-Churn", "Actual Churn"],
            text_auto=True,
            color_continuous_scale="Blues",
            title="Held-Out Confusion Matrix"
        )

        fig.update_layout(
            height=450,
            coloraxis_showscale=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.metric("True Positives", f"{TP:,}")
        st.metric("True Negatives", f"{TN:,}")
        st.metric("False Positives", f"{FP:,}")
        st.metric("False Negatives", f"{FN:,}")

    metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "Specificity",
            "F1 Score",
            "False Positive Rate",
            "False Negative Rate"
        ],
        "Score": [
            accuracy,
            precision,
            recall,
            specificity,
            f1,
            FP / (FP + TN),
            FN / (FN + TP)
        ]
    })

    fig = px.bar(
        metrics,
        x="Score",
        y="Metric",
        orientation="h",
        color="Score",
        color_continuous_scale="Blues",
        text_auto=".1%",
        title="Classification Metrics"
    )

    fig.update_layout(
        height=450,
        coloraxis_showscale=False,
        yaxis_title=""
    )

    fig.update_xaxes(
        tickformat=".0%",
        range=[0, 1.05]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Business Interpretation")

    c1, c2 = st.columns(2)

    with c1:
        st.warning(
            f"{FN:,} actual churners were not flagged. "
            "These represent missed targeting opportunities."
        )

    with c2:
        st.info(
            f"{FP:,} non-churners were flagged. "
            "These may consume unnecessary intervention resources."
        )

    st.caption(
        "These results use the research threshold of 0.45."
    )

    with st.expander("Original Research Confusion Matrix"):
        show_figure("fig_test_confusion_xgb.png")

# 3. Calibration
with tabs[2]:

    st.subheader("Probability Calibration")

    st.write(
        "Calibration assesses whether predicted churn "
        "probabilities correspond to observed churn frequencies."
    )

    c1, c2 = st.columns(2)

    c1.metric("Brier Score", "0.102")
    c2.metric("ROC-AUC", "0.931")

    show_figure(
        "fig_test_calibration.png",
        "Calibration results from the held-out test dataset."
    )

    st.markdown(
        """
        **Interpretation**

        - ROC-AUC measures discrimination between churners
          and non-churners.
        - Brier score measures squared probability error.
        - Lower Brier scores indicate better probability accuracy.
        - Strong discrimination does not automatically imply
          strong calibration.
        """
    )

# 4. Gains and lift
with tabs[3]:

    st.subheader("Customer Targeting Effectiveness")

    st.write(
        "Evaluate how effectively the model concentrates "
        "actual churners among the highest-ranked customers."
    )

    show_figure(
        "fig_gains_lift.png",
        "Historical targeting performance on held-out customers."
    )

    gains = load_table("table_gains_lift.csv")

    if gains is not None:

        st.subheader("Gains and Lift Results")

        st.dataframe(
            gains,
            use_container_width=True
        )

    st.info(
        "Lift compares model-based targeting against "
        "random customer selection."
    )

    st.caption(
        "Identifying actual churners does not demonstrate "
        "that an intervention would successfully retain them."
    )

    if st.button("Open Retention Command Centre"):
        st.switch_page(
            "pages/3_Retention_Command_Centre.py"
        )

# 5. Decision utility
with tabs[4]:

    st.subheader("Decision Curve Analysis")

    st.write(
        "Assess the potential net benefit of using model "
        "predictions to guide customer intervention decisions."
    )

    show_figure(
        "fig_decision_curve.png",
        "Net benefit across decision probability thresholds."
    )

    st.markdown(
        """
        **Decision strategies**

        - Model-guided intervention: target customers using
          predicted churn probabilities.
        - Intervene for all: contact every eligible customer.
        - Intervene for none: do not initiate interventions.
        """
    )

    st.caption(
        "Decision curve net benefit is a threshold-weighted "
        "classification utility measure, not monetary profit."
    )

    st.divider()

    st.subheader("Illustrative Classification Cost Analysis")

    c1, c2 = st.columns(2)

    with c1:

        fp_cost = st.number_input(
            "Assumed Cost per False Positive (UGX)",
            min_value=0,
            value=5000,
            step=1000
        )

    with c2:

        fn_cost = st.number_input(
            "Assumed Cost per False Negative (UGX)",
            min_value=0,
            value=50000,
            step=5000
        )

    false_positive_cost = FP * fp_cost
    false_negative_cost = FN * fn_cost

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "False Positive Cost",
        f"UGX {false_positive_cost:,.0f}"
    )

    c2.metric(
        "False Negative Cost",
        f"UGX {false_negative_cost:,.0f}"
    )

    c3.metric(
        "Total Scenario Cost",
        f"UGX {false_positive_cost + false_negative_cost:,.0f}"
    )

    st.caption(
        "Illustrative costs only. Actual intervention costs "
        "and missed-churn costs have not been established."
    )

# 6. Research validation
with tabs[5]:

    st.subheader("Research Validation Framework")

    c1, c2, c3 = st.columns(3)

    c1.metric("Full Dataset", "25,278")
    c2.metric("Held-Out Test Set", "5,056")
    c3.metric("Model Input Features", "19")

    validation = pd.DataFrame({
        "Validation Component": [
            "Held-out predictive evaluation",
            "Probability calibration",
            "Onboarding cohort analysis",
            "SHAP faithfulness",
            "SHAP stability",
            "SHAP compactness",
            "Explanation agreement",
            "Prospective validation",
            "Independent deployment validation",
            "Intervention effectiveness",
            "Fairness assessment"
        ],
        "Status": [
            "Completed",
            "Completed",
            "Completed",
            "Completed",
            "Completed",
            "Completed",
            "Completed",
            "Required",
            "Required",
            "Required",
            "Required"
        ]
    })

    st.dataframe(
        validation,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Onboarding Cohort Evaluation")

    st.metric("Reported Cohort ROC-AUC", "0.915")

    st.caption(
        "The onboarding cohort analysis is retrospective "
        "and should not be interpreted as prospective validation."
    )

    st.subheader("Research Limitations")

    st.markdown(
        """
        - Data originates from a single PAYGo solar provider.
        - Temporal availability of engagement and service
          features requires further verification.
        - Full-dataset exploratory analysis informed
          feature selection.
        - Performance varies across customer subgroups.
        - SHAP explanations do not establish causality.
        - The deployment candidate requires independent
          validation before operational use.
        """
    )

    model_card = RESULTS / "model_card.txt"

    if model_card.exists():

        with st.expander("View Research Model Card"):

            st.text(
                model_card.read_text(
                    encoding="utf-8",
                    errors="replace"
                )
            )

st.divider()

st.warning(
    "Research prototype. All reported predictive performance "
    "relates to the evaluated model, not independent validation "
    "of the full-data deployment candidate."
)
