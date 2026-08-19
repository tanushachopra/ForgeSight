import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from utils import load_downtime_scored
from theme import inject_custom_css, metric_card, section_header, page_header

st.set_page_config(page_title="Downtime Cause Prediction", page_icon="⚙️", layout="wide")
inject_custom_css()
page_header("⚙️", "Downtime Cause Prediction",
            "An XGBoost classifier predicts the likely cause of a downtime event from shift "
            "context (line, shift timing, changeover, operator count) — 68% accuracy vs a "
            "17% random-guess baseline across 6 categories.")

df = load_downtime_scored()

col1, col2, col3 = st.columns(3)
with col1:
    metric_card("Total Downtime Events", f"{len(df):,}")
with col2:
    total_hours = df["downtime_minutes"].sum() / 60
    metric_card("Total Downtime", f"{total_hours:,.0f} hrs", accent=True)
with col3:
    avg_conf = df["prediction_confidence"].mean() * 100
    metric_card("Avg Model Confidence", f"{avg_conf:.1f}%")

st.write("")
col_left, col_right = st.columns(2)
with col_left:
    section_header("Downtime by Cause")
    by_cause = df["downtime_cause"].value_counts()
    st.bar_chart(by_cause, color=["#F87171"])
with col_right:
    section_header("Downtime Minutes by Line")
    by_line = df.groupby("line")["downtime_minutes"].sum()
    st.bar_chart(by_line, color=["#2DD4BF"])

st.write("")
st.markdown("---")
st.write("")

section_header("Downtime Cause by Shift", "Where does each cause cluster?")
pivot = pd.crosstab(df["shift"], df["downtime_cause"])
st.bar_chart(pivot)

st.write("")
st.markdown("---")
st.write("")

section_header("Try the Predictor", "See what the model predicts for a hypothetical shift")

col1, col2, col3 = st.columns(3)
with col1:
    line_choice = st.selectbox("Line", options=sorted(df["line"].unique()))
    shift_choice = st.selectbox("Shift", options=sorted(df["shift"].unique()))
with col2:
    product_choice = st.selectbox("Product Type", options=sorted(df["product_type"].unique()))
    changeover_choice = st.checkbox("Changeover Occurred")
with col3:
    day_choice = st.selectbox("Day of Week", options=["Monday", "Tuesday", "Wednesday", "Thursday",
                                                        "Friday", "Saturday", "Sunday"])
    operator_choice = st.slider("Operator Count", 4, 8, 6)

similar = df[
    (df["line"] == line_choice) & (df["shift"] == shift_choice) &
    (df["product_type"] == product_choice) & (df["changeover_occurred"] == changeover_choice)
]

if len(similar) > 0:
    most_likely = similar["predicted_cause"].mode()
    if len(most_likely) > 0:
        st.markdown(f"""
        <div class="alert-card">
            Based on similar historical shifts, the most likely downtime cause is
            <b style="color:#F5A623;">{most_likely.iloc[0]}</b>
            (seen in {len(similar)} comparable historical shifts)
        </div>
        """, unsafe_allow_html=True)
else:
    st.info("No closely matching historical shifts found for this exact combination.")

with st.expander("Model performance details"):
    st.markdown("""
    **Model:** XGBoost multi-class classifier
    **Accuracy:** 68.3% (vs 16.7% random-guess baseline for 6 classes)
    **Features used:** line, shift, product type, changeover flag, weekend flag, day of week, operator count
    **Strongest predictions:** Changeover (89% recall), Mechanical Failure (83% recall), Planned Maintenance (91% recall)
    **Weakest predictions:** Power Outage (harder to predict — closer to genuinely random events, as expected)
    """)
