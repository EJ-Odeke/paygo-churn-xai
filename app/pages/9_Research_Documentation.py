import os as _os; from pathlib import Path as _P; _os.chdir(_P(__file__).resolve().parent.parent)

import streamlit as st
import pandas as pd
import json

from pathlib import Path
from branding import apply_branding

st.set_page_config(
    page_title="Research Documentation",
    page_icon="ðŸ“š",
    layout="wide"
)

apply_branding()

BASE = Path(__file__).resolve().parent.parent
RESULTS = BASE / "results"
MODELS = BASE / "models"
ASSETS = BASE / "assets"

with open(
    MODELS / "model_config.json",
    encoding="utf-8"
) as f:
    config = json.load(f)


# ==========================================================
# HEADER
# ==========================================================

st.title("ðŸ“š Research Documentation Centre")

st.caption(
    "Academic Research | Methodology | System Architecture "
    "| Model Governance"
)

st.divider()

st.markdown("""
### Explainable AI for PAYGo Solar Churn Prediction

#### A Case Study of Ignite Energy Access Uganda

**Researcher:** Odeke Elijah Faith  
**Registration Number:** JAN26/MAIDS/0789U  
**Programme:** Master's in Artificial Intelligence and Data Science  
**University:** Universal Technology and Management University (UTAMU)  
**Course:** CAI 8103 â€” Capstone II  
**Year:** 2026
""")

st.info(
    "An explainable machine learning research prototype "
    "for customer churn prediction, financial risk "
    "prioritisation and retention decision support "
    "within the PAYGo solar energy sector."
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Customers Studied", "25,278")
c2.metric("Predictive Features", len(config["features"]))
c3.metric("Held-Out ROC-AUC", "0.931")
c4.metric("Application Modules", "10")

st.divider()

tabs = st.tabs([
    "Research Overview",
    "Methodology",
    "System Architecture",
    "Feature Dictionary",
    "Research Findings",
    "Ethics & Limitations",
    "Deployment",
    "Research Resources"
])


# ==========================================================
# 1. RESEARCH OVERVIEW
# ==========================================================

with tabs[0]:

    st.header("Research Background")

    st.markdown("""
    Pay-As-You-Go (PAYGo) solar financing enables households
    to access clean energy through flexible instalment payments.

    Customer churn presents challenges to financial
    sustainability, customer retention and continued
    access to energy services.

    Traditional reporting approaches describe historical
    customer behaviour but may provide limited support
    for identifying customers at risk of churn.

    This research investigates the application of machine
    learning and Explainable Artificial Intelligence (XAI)
    to customer churn prediction and decision support.
    """)

    st.subheader("Research Problem")

    st.write(
        "PAYGo solar providers require reliable and "
        "interpretable methods for identifying customers "
        "at risk of churn, understanding associated risk "
        "factors and prioritising limited retention resources."
    )

    st.subheader("Research Aim")

    st.write(
        "To develop and evaluate an explainable machine "
        "learning framework for predicting customer churn "
        "and supporting retention decisions within the "
        "PAYGo solar energy sector."
    )

    st.subheader("Research Objective Alignment")

    objectives = pd.DataFrame({
        "Research Focus": [
            "Customer churn characteristics",
            "Predictive model development",
            "Explainable AI evaluation",
            "Retention decision support"
        ],
        "Implementation": [
            "Exploratory analysis and feature engineering",
            "Model training and held-out evaluation",
            "SHAP explanations and explanation quality assessment",
            "Risk segmentation and financial prioritisation"
        ],
        "Application Module": [
            "Executive Overview",
            "Model Performance",
            "Explainable AI Centre",
            "Retention Command Centre"
        ]
    })

    st.dataframe(
        objectives,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Implementation-oriented objective summary. "
        "The approved academic report remains the "
        "authoritative source for exact objective wording."
    )

    st.subheader("Research Contributions")

    st.markdown("""
    - Application of machine learning to PAYGo solar
      customer churn prediction.

    - Integration of global and customer-level
      explainable AI techniques.

    - Evaluation of explanation quality beyond
      predictive accuracy.

    - Integration of churn probabilities with
      financial exposure prioritisation.

    - Development of an interactive decision-support
      application for research demonstration.

    - Incorporation of model monitoring and
      governance capabilities.
    """)


# ==========================================================
# 2. METHODOLOGY
# ==========================================================

with tabs[1]:

    st.header("Research Methodology")

    st.write(
        "The research follows a structured machine "
        "learning workflow covering data preparation, "
        "model development, evaluation, explainability "
        "and decision-support implementation."
    )

    st.graphviz_chart("""
    digraph Methodology {

        graph [
            rankdir=TB,
            bgcolor="transparent",
            nodesep=0.4,
            ranksep=0.5
        ]

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#172B36",
            fontcolor="white",
            color="#F58220",
            fontname="Arial",
            margin=0.2
        ]

        edge [
            color="#F58220",
            penwidth=2
        ]

        A [label="Customer Data Collection"]
        B [label="Data Cleaning and Validation"]
        C [label="Exploratory Data Analysis"]
        D [label="Feature Engineering"]
        E [label="Training and Test Partition"]
        F [label="Model Training and Selection"]
        G [label="Hyperparameter and Threshold Selection"]
        H [label="Held-Out Model Evaluation"]
        I [label="Explainable AI Assessment"]
        J [label="Risk Segmentation and Prioritisation"]
        K [label="Streamlit Decision Support"]

        A -> B -> C -> D -> E -> F
        F -> G -> H -> I -> J -> K
    }
    """)

    st.subheader("Dataset Characteristics")

    dataset_summary = pd.DataFrame({
        "Characteristic": [
            "Total customer observations",
            "Churn prevalence",
            "Predictive features",
            "Held-out test observations",
            "Development observations",
            "Random seed",
            "Final selected algorithm",
            "Classification threshold"
        ],
        "Value": [
            "25,278",
            "59.1%",
            str(len(config["features"])),
            "5,056",
            "20,222",
            str(config.get("seed", 42)),
            "XGBoost",
            str(config["threshold"])
        ]
    })

    st.dataframe(
        dataset_summary,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Data Preparation")

    st.markdown("""
    - Customer-level data consolidation.
    - Data type and missing-value assessment.
    - Validation of demographic and payment variables.
    - Treatment of inconsistent recent payment records.
    - Engineering of repayment, engagement and service
      behaviour indicators.
    - Median imputation within the model pipeline.
    - Missing-value indicators for applicable features.
    """)

    st.subheader("Model Development")

    st.markdown("""
    Logistic Regression provides an interpretable
    benchmark for evaluating predictive performance.

    XGBoost captures nonlinear relationships and
    interactions between customer characteristics.

    The selected research model was evaluated using
    a held-out test dataset. A separate deployment
    candidate was subsequently refitted using the
    full development dataset.
    """)

    st.subheader("Evaluation Framework")

    evaluation = pd.DataFrame({
        "Dimension": [
            "Discrimination",
            "Classification",
            "Probability accuracy",
            "Explanation quality",
            "Customer targeting",
            "Decision utility"
        ],
        "Evaluation Methods": [
            "ROC-AUC and Average Precision",
            "Accuracy, Precision, Recall and F1",
            "Brier score and calibration curves",
            "Faithfulness, stability, compactness and agreement",
            "Gains, lift and risk segmentation",
            "Decision curve analysis"
        ]
    })

    st.dataframe(
        evaluation,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Reproducibility")

    with st.expander("View Model Configuration"):

        st.json(config)

    st.warning(
        "Full-dataset exploratory analysis informed feature "
        "selection. This limits the interpretation of the "
        "held-out evaluation as completely untouched validation."
    )


# ==========================================================
# 3. SYSTEM ARCHITECTURE
# ==========================================================

with tabs[2]:

    st.header("Application System Architecture")

    st.write(
        "The application integrates customer data, a trained "
        "machine learning pipeline, explainability services "
        "and interactive decision-support modules."
    )

    st.graphviz_chart("""
    digraph Architecture {

        graph [
            rankdir=TB,
            bgcolor="transparent",
            nodesep=0.3,
            ranksep=0.7
        ]

        node [
            shape=box,
            style="rounded,filled",
            fontname="Arial",
            fontcolor="white",
            fillcolor="#172B36",
            color="#F58220",
            margin=0.15
        ]

        edge [
            color="#F58220",
            penwidth=1.8
        ]

        A [label="Customer Data Sources"]
        B [label="Data Preparation and Feature Engineering"]
        C [label="Customer Feature Dataset"]
        D [label="Preprocessing Pipeline"]
        E [label="XGBoost Prediction Engine", fillcolor="#F58220"]
        F [label="SHAP Explanation Engine"]
        G [label="Risk Segmentation Engine"]
        H [label="Financial Exposure Assessment"]
        I [label="Streamlit Decision Support Application"]

        J [label="Customer Prediction"]
        K [label="Risk Explorer"]
        L [label="Retention Centre"]
        M [label="Model Monitoring"]

        A -> B -> C -> D -> E

        E -> F
        E -> G
        G -> H

        F -> I
        G -> I
        H -> I

        I -> J
        I -> K
        I -> L
        I -> M
    }
    """)

    st.subheader("Application Modules")

    modules = pd.DataFrame({
        "Module": [
            "Executive Overview",
            "Customer Prediction",
            "Customer Risk Explorer",
            "Retention Command Centre",
            "Explainable AI Centre",
            "Batch Prediction",
            "Model Performance",
            "What-If Simulator",
            "Model Monitoring",
            "Research Documentation"
        ],
        "Purpose": [
            "Population-level churn and exposure insights",
            "Individual predictions and SHAP explanations",
            "Customer filtering and risk prioritisation",
            "Capacity and budget-based targeting",
            "Global explainability and explanation evaluation",
            "Scoring multiple customer records",
            "Held-out model evaluation",
            "Hypothetical model sensitivity analysis",
            "Data quality and distribution drift assessment",
            "Research methodology and governance"
        ]
    })

    st.dataframe(
        modules,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Technology Stack")

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "Pandas",
            "NumPy",
            "Scikit-learn",
            "XGBoost",
            "SHAP",
            "Streamlit",
            "Plotly",
            "Joblib",
            "Jupyter Notebook"
        ],
        "Application": [
            "Core programming environment",
            "Data processing and manipulation",
            "Numerical computation",
            "Preprocessing and evaluation",
            "Predictive machine learning",
            "Model explainability",
            "Interactive web application",
            "Interactive visualisation",
            "Model serialisation",
            "Research experimentation"
        ]
    })

    st.dataframe(
        technologies,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Application Directory Structure")

    st.code("""
paygo-churn-intelligence/
â”‚
â”œâ”€â”€ app.py
â”œâ”€â”€ branding.py
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ README.md
â”œâ”€â”€ .gitignore
â”‚
â”œâ”€â”€ .streamlit/
â”‚   â””â”€â”€ config.toml
â”‚
â”œâ”€â”€ pages/
â”‚   â”œâ”€â”€ 1_Customer_Prediction.py
â”‚   â”œâ”€â”€ 2_Customer_Risk_Explorer.py
â”‚   â”œâ”€â”€ 3_Retention_Command_Centre.py
â”‚   â”œâ”€â”€ 4_Explainable_AI_Centre.py
â”‚   â”œâ”€â”€ 5_Batch_Prediction.py
â”‚   â”œâ”€â”€ 6_Model_Performance.py
â”‚   â”œâ”€â”€ 7_What_If_Simulator.py
â”‚   â”œâ”€â”€ 8_Model_Monitoring.py
â”‚   â””â”€â”€ 9_Research_Documentation.py
â”‚
â”œâ”€â”€ models/
â”‚   â”œâ”€â”€ model_xgboost_evaluated.joblib
â”‚   â”œâ”€â”€ model_xgboost_deployment.joblib
â”‚   â””â”€â”€ model_config.json
â”‚
â”œâ”€â”€ data/
â”‚   â””â”€â”€ model_data.csv
â”‚
â”œâ”€â”€ results/
â”‚   â”œâ”€â”€ model_card.txt
â”‚   â””â”€â”€ Research result tables
â”‚
â””â”€â”€ assets/
    â”œâ”€â”€ ignite_logo.png
    â””â”€â”€ Research visualisations
    """, language="text")


# ==========================================================
# 4. FEATURE DICTIONARY
# ==========================================================

with tabs[3]:

    st.header("Model Feature Dictionary")

    st.write(
        "The predictive model uses 19 customer-level "
        "features representing financial behaviour, "
        "customer characteristics, engagement and "
        "service interactions."
    )

    feature_dictionary = pd.DataFrame([
        (
            "repayment_rate",
            "Financial",
            "Percentage of contractual value repaid"
        ),
        (
            "contract_value",
            "Financial",
            "Customer contractual financial value"
        ),
        (
            "n_contracts",
            "Contract",
            "Number of customer contracts"
        ),
        (
            "tenure",
            "Contract",
            "Customer relationship duration"
        ),
        (
            "payment_3m",
            "Financial",
            "Total payments during the recent three-month window"
        ),
        (
            "avg_payment_3m",
            "Financial",
            "Average payment during the recent three-month window"
        ),
        (
            "volatility_3m",
            "Financial",
            "Variability of recent customer payments"
        ),
        (
            "payment_frequency",
            "Financial",
            "Estimated frequency of recent payments"
        ),
        (
            "age",
            "Demographic",
            "Customer age in years"
        ),
        (
            "gender_male",
            "Demographic",
            "Binary gender encoding: male 1, female 0"
        ),
        (
            "contact_intensity",
            "Engagement",
            "Tenure-adjusted customer contact activity"
        ),
        (
            "outbound_calls",
            "Engagement",
            "Number of outbound calls"
        ),
        (
            "outbound_share",
            "Engagement",
            "Proportion of calls classified as outbound"
        ),
        (
            "unanswered_calls",
            "Engagement",
            "Number of unanswered calls"
        ),
        (
            "received_calls",
            "Engagement",
            "Number of received calls"
        ),
        (
            "ivr_calls",
            "Engagement",
            "Interactive voice response call activity"
        ),
        (
            "csat_calls",
            "Engagement",
            "Customer satisfaction-related calls"
        ),
        (
            "service_issue_rate",
            "Service",
            "Tenure-adjusted complaint and follow-up activity"
        ),
        (
            "repossession_tickets",
            "Service",
            "Number of repossession-related tickets"
        )
    ], columns=[
        "Feature",
        "Category",
        "Description"
    ])

    category = st.selectbox(
        "Filter Feature Category",
        ["All"] + sorted(
            feature_dictionary["Category"].unique().tolist()
        )
    )

    filtered = feature_dictionary.copy()

    if category != "All":

        filtered = filtered[
            filtered["Category"] == category
        ]

    st.dataframe(
        filtered,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download Feature Dictionary",
        data=feature_dictionary.to_csv(index=False),
        file_name="feature_dictionary.csv",
        mime="text/csv"
    )

    st.subheader("Engineered Feature Definitions")

    st.markdown("**Payment Frequency**")

    st.latex(
        r"PaymentFrequency = "
        r"\frac{Payment_{3m}}{AveragePayment_{3m}}"
    )

    st.markdown("**Contact Intensity**")

    st.latex(
        r"ContactIntensity = "
        r"\frac{TotalCalls}{Tenure} \times 30"
    )

    st.markdown("**Outbound Call Share**")

    st.latex(
        r"OutboundShare = "
        r"\frac{OutboundCalls}{TotalCalls}"
    )

    st.markdown("**Service Issue Rate**")

    st.latex(
        r"ServiceIssueRate = "
        r"\frac{ComplaintTickets + FollowupTickets}"
        r"{Tenure} \times 365"
    )

    st.caption(
        "The contact and service rate formulas assume "
        "tenure is measured in days. Undefined ratios "
        "are treated as missing values."
    )

    st.subheader("Decision-Support Variables")

    st.markdown("""
    The following variables support financial
    prioritisation but are not additional predictive
    model inputs.
    """)

    st.markdown("**Risk-Weighted Outstanding Balance**")

    st.latex(
        r"Exposure_i = P(Churn_i) "
        r"\times OutstandingBalance_i"
    )

    st.markdown("**Customer Value Indicator**")

    st.latex(
        r"CustomerValue_i = TotalAmountPaid_i "
        r"\times \frac{RepaymentRate_i}{100}"
    )

    st.warning(
        "Risk-weighted outstanding balance is an "
        "exposure proxy, not an estimate of expected "
        "credit loss or guaranteed financial recovery."
    )


# ==========================================================
# 5. RESEARCH FINDINGS
# ==========================================================

with tabs[4]:

    st.header("Key Research Findings")

    st.subheader("Predictive Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("ROC-AUC", "0.931")
    c2.metric("Accuracy", "86.0%")
    c3.metric("Precision", "89.5%")
    c4.metric("Recall", "86.4%")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("F1 Score", "0.879")
    c2.metric("Average Precision", "0.955")
    c3.metric("Brier Score", "0.102")
    c4.metric("Test Customers", "5,056")

    st.caption(
        "Reported results for the evaluated XGBoost "
        "model at the selected threshold of 0.45."
    )

    st.divider()

    st.subheader("Key Churn Risk Factors")

    importance = pd.DataFrame({
        "Feature": [
            "Contact intensity",
            "Repayment rate",
            "Service issue rate",
            "Recent payments",
            "Outbound calls"
        ],
        "SHAP Importance Share (%)": [
            29.88,
            23.00,
            12.52,
            7.33,
            6.28
        ]
    })

    st.bar_chart(
        importance.set_index("Feature"),
        horizontal=True,
        color="#F58220"
    )

    st.dataframe(
        importance,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Reported global SHAP importance shares. "
        "Feature importance does not establish "
        "the direction or causality of an effect."
    )

    st.subheader("Customer Risk Segmentation")

    risk_segments = pd.DataFrame({
        "Segment": ["Low", "Medium", "High"],
        "Probability Range": [
            "0% to below 30%",
            "30% to below 80%",
            "80% to 100%"
        ],
        "Test Customers": [
            1712,
            1025,
            2319
        ],
        "Observed Churn Rate": [
            "13.6%",
            "50.7%",
            "96.3%"
        ],
        "Risk-Weighted Balance (UGX)": [
            56526000,
            169367000,
            1019769000
        ]
    })

    st.dataframe(
        risk_segments,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Risk-Weighted Balance (UGX)":
                st.column_config.NumberColumn(
                    format="%,.0f"
                )
        }
    )

    st.subheader("Financial Exposure Prioritisation")

    st.metric(
        "High-Risk Segment Exposure Proxy",
        "UGX 1.02 Billion"
    )

    st.write(
        "The highest-ranked 20% of medium-risk customers "
        "accounted for approximately 38.1% of the "
        "medium-risk segment's risk-weighted balance."
    )

    st.subheader("Onboarding Cohort Analysis")

    st.metric(
        "Reported Cohort ROC-AUC",
        "0.915"
    )

    st.caption(
        "Retrospective cohort analysis, not independent "
        "prospective validation."
    )

    st.subheader("Research Interpretation")

    st.markdown("""
    The findings demonstrate the potential of combining
    predictive machine learning with explainable AI
    for customer risk identification.

    Financial and engagement-related characteristics
    contribute substantially to model predictions.

    Risk segmentation provides a practical framework
    for differentiating customer review priorities.

    The effectiveness of actual retention interventions
    remains to be established through operational
    evaluation.
    """)

    st.warning(
        "The reported results relate to the evaluated "
        "research model. The full-data refitted deployment "
        "candidate has not been independently validated."
    )


# ==========================================================
# 6. ETHICS AND LIMITATIONS
# ==========================================================

with tabs[5]:

    st.header("Responsible AI and Research Ethics")

    ethics = pd.DataFrame({
        "Principle": [
            "Data privacy",
            "Confidentiality",
            "Transparency",
            "Human oversight",
            "Fairness",
            "Accountability",
            "Customer protection"
        ],
        "Requirement": [
            "Restrict access to customer-level information",
            "Prevent unauthorised disclosure of research data",
            "Provide interpretable prediction explanations",
            "Require human review before customer interventions",
            "Assess potential demographic and subgroup disparities",
            "Document model versions and operational decisions",
            "Avoid punitive actions based solely on model scores"
        ]
    })

    st.dataframe(
        ethics,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Research Limitations")

    limitations = [
        (
            "Single-company dataset",
            "The findings may not generalise to other "
            "PAYGo providers or geographical markets."
        ),
        (
            "Temporal feature availability",
            "The timing of call and service-ticket "
            "information relative to churn requires "
            "further verification."
        ),
        (
            "Exploratory feature selection",
            "Full-dataset exploratory analysis informed "
            "feature selection, limiting strict "
            "independence of held-out evaluation."
        ),
        (
            "Retrospective validation",
            "Historical evaluation does not establish "
            "future production performance."
        ),
        (
            "Subgroup performance",
            "Predictive performance varies across "
            "customer groups. Reported recall for the "
            "high-engagement subgroup was approximately "
            "45.2%."
        ),
        (
            "Fairness assessment",
            "Formal fairness testing has not been "
            "completed. Demographic features require "
            "additional governance review."
        ),
        (
            "Causal interpretation",
            "SHAP explanations and hypothetical scenarios "
            "do not establish causal relationships."
        ),
        (
            "Financial exposure",
            "Risk-weighted balances are prioritisation "
            "proxies rather than expected financial losses."
        ),
        (
            "Intervention effectiveness",
            "The impact of retention actions has not "
            "been established through controlled trials."
        ),
        (
            "Deployment validation",
            "The full-data refitted model requires "
            "independent evaluation before operational use."
        )
    ]

    for title, description in limitations:

        with st.expander(title):

            st.write(description)

    st.subheader("Recommended Future Research")

    st.markdown("""
    - Prospective validation using future customer cohorts.
    - Multi-provider and cross-market model evaluation.
    - Temporal leakage assessment.
    - Formal fairness and subgroup performance analysis.
    - Controlled retention intervention experiments.
    - Survival analysis and time-to-churn modelling.
    - Production monitoring and model recalibration.
    - Cost-sensitive and uplift modelling approaches.
    """)

    st.error(
        "Model predictions must not be used as the sole "
        "basis for repossession, service restriction, "
        "credit denial or other adverse customer decisions."
    )


# ==========================================================
# 7. DEPLOYMENT AND GOVERNANCE
# ==========================================================

with tabs[6]:

    st.header("Deployment and Model Governance")

    st.subheader("Model Lifecycle")

    st.graphviz_chart("""
    digraph Lifecycle {

        graph [
            rankdir=TB,
            bgcolor="transparent",
            ranksep=0.5
        ]

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#172B36",
            fontcolor="white",
            color="#F58220",
            fontname="Arial"
        ]

        edge [
            color="#F58220",
            penwidth=2
        ]

        A [label="Research Model Development"]
        B [label="Held-Out Evaluation"]
        C [label="Full-Data Deployment Candidate"]
        D [label="Independent Validation Required"]
        E [label="Governance and Approval"]
        F [label="Controlled Operational Pilot"]
        G [label="Performance and Drift Monitoring"]
        H [label="Review and Approved Retraining"]

        A -> B -> C -> D -> E -> F -> G -> H
        H -> D
    }
    """)

    st.subheader("Model Artefacts")

    artefacts = pd.DataFrame({
        "Artefact": [
            "model_xgboost_evaluated.joblib",
            "model_xgboost_deployment.joblib",
            "model_config.json",
            "model_card.txt"
        ],
        "Purpose": [
            "Model associated with reported held-out evaluation",
            "Full-data refitted candidate for demonstration",
            "Feature definitions and model configuration",
            "Model documentation and limitations"
        ]
    })

    st.dataframe(
        artefacts,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Deployment Readiness")

    readiness = pd.DataFrame({
        "Requirement": [
            "Research model development",
            "Held-out model evaluation",
            "Explainable AI assessment",
            "Interactive application",
            "Batch prediction capability",
            "On-demand drift monitoring",
            "Independent deployment validation",
            "Prospective validation",
            "Fairness assessment",
            "Access control and security review",
            "Production integration",
            "Operational approval"
        ],
        "Status": [
            "Completed",
            "Completed",
            "Completed",
            "Prototype implemented",
            "Prototype implemented",
            "Prototype implemented",
            "Required",
            "Required",
            "Required",
            "Required",
            "Not implemented",
            "Required"
        ]
    })

    st.dataframe(
        readiness,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Local Application Installation")

    st.code(
        "py -3.14 -m pip install -r requirements.txt",
        language="powershell"
    )

    st.subheader("Launch Application")

    st.code(
        "py -3.14 -m streamlit run app.py",
        language="powershell"
    )

    st.markdown(
        "**Local application URL:** "
        "[http://localhost:8501](http://localhost:8501)"
    )

    st.subheader("Recommended Monitoring Policy")

    monitoring = pd.DataFrame({
        "Monitoring Activity": [
            "Input schema validation",
            "Missing-value assessment",
            "Feature drift",
            "Prediction drift",
            "Observed outcome performance",
            "Fairness and subgroup assessment",
            "Model review"
        ],
        "Suggested Frequency": [
            "Every scoring batch",
            "Every scoring batch",
            "Weekly",
            "Weekly",
            "When outcomes mature",
            "Monthly or when sufficient data is available",
            "Quarterly or following material degradation"
        ]
    })

    st.dataframe(
        monitoring,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Suggested monitoring frequencies are illustrative "
        "and require operational agreement."
    )

    st.warning(
        "The application is currently a research prototype "
        "and is not approved for autonomous production "
        "decision-making."
    )


# ==========================================================
# 8. RESEARCH RESOURCES
# ==========================================================

with tabs[7]:

    st.header("Research Resources and Artefacts")

    st.subheader("Model Card")

    model_card = RESULTS / "model_card.txt"

    if model_card.exists():

        model_card_content = model_card.read_text(
            encoding="utf-8",
            errors="replace"
        )

        with st.expander(
            "View Complete Model Card",
            expanded=True
        ):

            st.text(model_card_content)

        st.download_button(
            "Download Model Card",
            data=model_card_content,
            file_name="model_card.txt",
            mime="text/plain"
        )

    else:

        st.warning("Model card file not available.")

    st.divider()

    st.subheader("Research Result Tables")

    tables = sorted(RESULTS.glob("table_*.csv"))

    if tables:

        selected_table = st.selectbox(
            "Select Research Table",
            tables,
            format_func=lambda x: (
                x.stem
                .replace("table_", "")
                .replace("_", " ")
                .title()
            )
        )

        try:

            table = pd.read_csv(selected_table)

            st.dataframe(
                table,
                use_container_width=True
            )

            st.download_button(
                "Download Selected Table",
                data=selected_table.read_bytes(),
                file_name=selected_table.name,
                mime="text/csv"
            )

        except Exception as e:

            st.warning(
                f"Unable to display selected table: {e}"
            )

    else:

        st.info("No research result tables available.")

    st.divider()

    st.subheader("Research Visualisations")

    figures = sorted(
        list(ASSETS.glob("fig_*.png"))
        + list(ASSETS.glob("fig_*.jpg"))
    )

    if figures:

        selected_figure = st.selectbox(
            "Select Research Figure",
            figures,
            format_func=lambda x: (
                x.stem
                .replace("fig_", "")
                .replace("_", " ")
                .title()
            )
        )

        st.image(
            str(selected_figure),
            use_container_width=True
        )

        st.download_button(
            "Download Selected Figure",
            data=selected_figure.read_bytes(),
            file_name=selected_figure.name,
            mime=(
                "image/jpeg"
                if selected_figure.suffix == ".jpg"
                else "image/png"
            )
        )

    else:

        st.info("No research figures available.")

    st.divider()

    st.subheader("Foundational References")

    st.markdown("""
    **XGBoost**

    Chen, T., & Guestrin, C. (2016).
    XGBoost: A scalable tree boosting system.
    Proceedings of the 22nd ACM SIGKDD International
    Conference on Knowledge Discovery and Data Mining.

    [View publication](https://doi.org/10.1145/2939672.2939785)

    ---

    **SHAP**

    Lundberg, S. M., & Lee, S. I. (2017).
    A unified approach to interpreting model predictions.
    Advances in Neural Information Processing Systems, 30.

    [View publication](https://arxiv.org/abs/1705.07874)

    ---

    **Decision Curve Analysis**

    Vickers, A. J., & Elkin, E. B. (2006).
    Decision curve analysis: A novel method for evaluating
    prediction models.
    Medical Decision Making, 26(6), 565â€“574.

    [View publication](https://doi.org/10.1177/0272989X06295361)
    """)

    st.caption(
        "These are foundational methodological references. "
        "The complete bibliography is maintained in "
        "the academic research report."
    )

    st.subheader("Research Citation")

    citation = (
        "Odeke, E. F. (2026). Explainable AI for PAYGo "
        "Solar Churn Prediction: A Case Study of Ignite "
        "Energy Access Uganda. Master's Capstone II "
        "Research Project, Universal Technology and "
        "Management University."
    )

    st.code(citation, language="text")

    st.download_button(
        "Download Research Citation",
        data=citation,
        file_name="research_citation.txt",
        mime="text/plain"
    )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown("""
<div style="
    background-color:#172B36;
    border-left:5px solid #F58220;
    padding:25px;
    border-radius:10px;
    text-align:center;
">
    <h3 style="color:#FFCB05;">
        PAYGo Churn Intelligence
    </h3>

    <p style="color:white;">
        Explainable AI for PAYGo Solar Churn Prediction
    </p>

    <p style="color:#CBD5E1;">
        Odeke Elijah Faith | JAN26/MAIDS/0789U
        <br>
        Universal Technology and Management University
        <br>
        Master's in Artificial Intelligence and Data Science
        <br>
        Capstone II â€” 2026
    </p>

    <p style="color:#F58220;font-size:12px;">
        Academic Research Prototype | Responsible AI
    </p>
</div>
""", unsafe_allow_html=True)
