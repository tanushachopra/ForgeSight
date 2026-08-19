import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from utils import load_oee_data
from theme import inject_custom_css, metric_card, section_header, page_header

st.set_page_config(page_title="OEE & Loss Analysis", page_icon="📊", layout="wide")
inject_custom_css()
page_header("📊", "OEE & Loss Analysis",
            "OEE = Availability × Performance × Quality. Breaking down exactly where "
            "production is losing time and output, by line and shift.")

oee_df = load_oee_data()

col1, col2 = st.columns(2)
with col1:
    line_choice = st.selectbox("Select Line", options=["All Lines"] + sorted(oee_df["line"].unique().tolist()))
with col2:
    shift_choice = st.selectbox("Select Shift", options=["All Shifts"] + sorted(oee_df["shift"].unique().tolist()))

filtered = oee_df.copy()
if line_choice != "All Lines":
    filtered = filtered[filtered["line"] == line_choice]
if shift_choice != "All Shifts":
    filtered = filtered[filtered["shift"] == shift_choice]

st.write("")
col1, col2, col3, col4 = st.columns(4)
with col1:
    metric_card("OEE", f"{filtered['oee'].mean()*100:.1f}%", accent=True)
with col2:
    metric_card("Availability", f"{filtered['availability'].mean()*100:.1f}%")
with col3:
    metric_card("Performance", f"{filtered['performance'].mean()*100:.1f}%")
with col4:
    metric_card("Quality", f"{filtered['quality'].mean()*100:.1f}%")

st.write("")
st.markdown("---")
st.write("")

section_header("Loss Breakdown (Equivalent Lost Units)", "Where is output actually being lost?")

loss_summary = pd.Series({
    "Availability Loss (downtime)": filtered["availability_loss_units"].sum(),
    "Performance Loss (slow running)": filtered["performance_loss_units"].sum(),
    "Quality Loss (defects)": filtered["quality_loss_units"].sum(),
})
st.bar_chart(loss_summary, color=["#F87171"])

st.write("")
st.markdown("---")
st.write("")

section_header("OEE Trend Over Time")
monthly_oee = filtered.groupby(filtered["date"].dt.to_period("M").dt.to_timestamp())["oee"].mean() * 100
st.line_chart(monthly_oee, color=["#F5A623"])

st.write("")
with st.expander("How OEE is calculated"):
    st.markdown("""
    - **Availability** = Run Time / Planned Production Time — penalizes downtime
    - **Performance** = Actual Output / (Run Time × Ideal Rate) — penalizes running slower than the ideal cycle time
    - **Quality** = Good Units / Total Units Produced — penalizes defects
    - **OEE** = Availability × Performance × Quality

    World-class OEE benchmark is typically **85%**. This plant's current overall OEE gives a
    clear, quantified starting point for lean improvement initiatives.
    """)
