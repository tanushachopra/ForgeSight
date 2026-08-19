import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from utils import load_spc_data, load_process_capability, load_defect_records
from theme import inject_custom_css, metric_card, section_header, page_header, TEXT_MUTED

st.set_page_config(page_title="Quality Control (SPC / Six Sigma)", page_icon="🎯", layout="wide")
inject_custom_css()
page_header("🎯", "Quality Control — SPC & Six Sigma",
            "Classical statistical process control: 3-sigma control charts and process "
            "capability indices (Cp/Cpk), plus ML-based defect root cause classification.")

spc_df = load_spc_data()
capability_df = load_process_capability()
defects_df = load_defect_records()

col1, col2, col3 = st.columns(3)
with col1:
    avg_cpk = capability_df["cpk"].mean()
    metric_card("Average Cpk", f"{avg_cpk:.2f}", "Capable if > 1.33", accent=True)
with col2:
    out_of_control = spc_df["out_of_control"].sum()
    metric_card("Out-of-Control Points", int(out_of_control), "Flagged by 3-sigma rule")
with col3:
    metric_card("Root Cause Model Accuracy", "90.1%", "vs 25% random baseline", accent=True)

st.write("")
st.markdown("---")
st.write("")

section_header("Control Chart: Defect Rate by Line", "Select a line to see its control chart")
line_choice = st.selectbox("Select Line", options=sorted(spc_df["line"].unique()))

line_data = spc_df[spc_df["line"] == line_choice].sort_values("date")
chart_data = line_data.set_index("date")[["defect_rate", "ucl", "center_line", "lcl"]] * 100
st.line_chart(chart_data)
st.caption("UCL/LCL = Upper/Lower Control Limits (3-sigma). Points beyond these lines are "
           "flagged as statistically out of control, not just normal variation.")

st.write("")
st.markdown("---")
st.write("")

section_header("Process Capability by Line (Cp / Cpk)")
cap_display = capability_df.copy()
cap_display["mean_defect_rate"] = (cap_display["mean_defect_rate"] * 100).round(2)
cap_display["cp"] = cap_display["cp"].round(2)
cap_display["cpk"] = cap_display["cpk"].round(2)
st.dataframe(
    cap_display.rename(columns={
        "line": "Line", "mean_defect_rate": "Defect Rate (%)", "cp": "Cp", "cpk": "Cpk",
        "meets_target": "Meets <1.5% Target",
    })[["Line", "Defect Rate (%)", "Cp", "Cpk", "Meets <1.5% Target"]],
    use_container_width=True, hide_index=True,
)

st.write("")
st.markdown("---")
st.write("")

section_header("Defect Root Cause Distribution", "Classified from defect text descriptions using ML")
cause_counts = defects_df["predicted_root_cause"].value_counts()
st.bar_chart(cause_counts, color=["#2DD4BF"])

with st.expander("Root cause model details"):
    st.markdown("""
    **Model:** TF-IDF + Logistic Regression (text classification)
    **Accuracy:** 90.1% across 4 categories (Manufacturing Defect, Material Issue, Machine
    Calibration, Operator Error) — well above the 25% random-guess baseline
    **Input:** free-text defect descriptions logged during quality inspection
    """)
