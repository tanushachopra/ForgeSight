import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from utils import load_cycle_time_scored
from theme import inject_custom_css, metric_card, section_header, page_header

st.set_page_config(page_title="Cycle Time Analysis", page_icon="⏱️", layout="wide")
inject_custom_css()
page_header("⏱️", "Cycle Time Analysis",
            "XGBoost regression predicts cycle time (minutes per 100 units) from operational "
            "factors — supports the JD's 10-15% annual cycle time reduction target through "
            "identifying what actually drives cycle time.")

df = load_cycle_time_scored()

col1, col2, col3 = st.columns(3)
with col1:
    metric_card("Avg Cycle Time", f"{df['cycle_time_per_100'].mean():.2f} min/100 units")
with col2:
    metric_card("Model MAE", "2.7%", "Of average cycle time", accent=True)
with col3:
    metric_card("Model R²", "0.83", "Variance explained", accent=True)

st.write("")
col_left, col_right = st.columns(2)
with col_left:
    section_header("Cycle Time by Product Type", "The single biggest driver — 93% of model importance")
    by_product = df.groupby("product_type")["cycle_time_per_100"].mean()
    st.bar_chart(by_product, color=["#F5A623"])
with col_right:
    section_header("Cycle Time by Operator Count")
    by_operator = df.groupby("operator_count")["cycle_time_per_100"].mean()
    st.bar_chart(by_operator, color=["#2DD4BF"])

st.write("")
st.markdown("---")
st.write("")

section_header("Cycle Time by Line")
by_line = df.groupby("line")["cycle_time_per_100"].mean().sort_values()
st.bar_chart(by_line)

st.write("")
st.markdown("---")
st.write("")

section_header("What-If: Cycle Time Reduction Simulator",
               "See the estimated impact of lean initiatives on cycle time")

col1, col2 = st.columns(2)
with col1:
    reduction_pct = st.slider("Target Cycle Time Reduction (%)", 0, 20, 10)
with col2:
    st.write("")

current_avg = df["cycle_time_per_100"].mean()
projected_avg = current_avg * (1 - reduction_pct / 100)
current_output_estimate = 100 / current_avg
projected_output_estimate = 100 / projected_avg
output_gain_pct = (projected_output_estimate / current_output_estimate - 1) * 100

col1, col2, col3 = st.columns(3)
with col1:
    metric_card("Current Avg Cycle Time", f"{current_avg:.2f} min/100")
with col2:
    metric_card("Projected Cycle Time", f"{projected_avg:.2f} min/100", accent=True)
with col3:
    metric_card("Estimated Output Gain", f"+{output_gain_pct:.1f}%", "At same run time", accent=True)

st.write("")
with st.expander("Model performance details"):
    st.markdown("""
    **Model:** XGBoost regression
    **MAE:** 0.27 min/100 units (2.7% of average cycle time)
    **R²:** 0.83
    **Top feature:** Product Type (93% of feature importance) — New Launch SKUs run significantly
    slower than Standard SKUs, which is expected (less line familiarity, less-tuned settings) and
    directly actionable — it points to where changeover/setup improvement effort should focus.
    """)
