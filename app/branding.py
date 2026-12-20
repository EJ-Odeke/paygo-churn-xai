
import streamlit as st
from pathlib import Path

BASE = Path(__file__).resolve().parent


def apply_branding():

    logo = BASE / "assets" / "ignite_logo.png"

    if logo.exists():
        st.logo(str(logo), size="large")

    st.html("""
<style>

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg, #172B36, #243D4B
    );
    border-right: 4px solid #F58220;
}

[data-testid="stSidebarNav"] a {
    color: #FFFFFF !important;
    border-radius: 8px;
    padding: 8px 12px;
    margin: 2px 0;
}

[data-testid="stSidebarNav"] a:hover {
    background-color: #F58220 !important;
}

[data-testid="stSidebarNav"] a[aria-current="page"] {
    background-color: #F58220 !important;
    color: #FFFFFF !important;
    font-weight: 700;
    border-left: 4px solid #FFCB05;
}

[data-testid="stSidebarNav"] a span {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #FFCB05 !important;
}

[data-testid="stLogo"] {
    max-height: 85px;
    object-fit: contain;
}

</style>
""")

    with st.sidebar:

        if not logo.exists():
            st.markdown("### ☀️ IGNITE")

        st.html("""
<div style="border-top:2px solid #F58220;
padding-top:12px; margin-top:10px;">

<div style="color:#FFCB05; font-size:16px;
font-weight:700; margin-bottom:5px;">
PAYGo Churn Intelligence
</div>

<div style="color:#CBD5E1; font-size:11px;
line-height:1.5;">
Explainable AI Decision Support
</div>

<div style="border-top:1px solid #49616E;
margin:12px 0;"></div>

<div style="color:#FFFFFF; font-size:13px;
font-weight:600;">
Odeke Elijah Faith
</div>

<div style="color:#CBD5E1; font-size:11px;
line-height:1.6;">
Master's in AI &amp; Data Science<br>
UTAMU | Capstone II | 2026
</div>

<div style="color:#F58220; font-size:10px;
margin-top:8px; font-weight:600;">
ACADEMIC RESEARCH PROTOTYPE
</div>

</div>
""")
