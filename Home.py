import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from utils import load_oee_data, load_capa_log, load_process_capability
from theme import inject_custom_css, metric_card, section_header, page_header, TEXT_MUTED

st.set_page_config(page_title="Production Excellence Intelligence Platform", page_icon="🏭", layout="wide")
inject_custom_css()

page_header("🏭", "Production Excellence Intelligence Platform",
            "OEE loss analysis, downtime cause prediction, cycle time optimization, and CAPA "
            "tracking for shop-floor manufacturing operations.")

oee_df = load_oee_data()
capa_df = load_capa_log()
capability_df = load_process_capability()

col1, col2, col3, col4 = st.columns(4)
with col1:
    metric_card("Overall Plant OEE", f"{oee_df['oee'].mean()*100:.1f}%", "World-class benchmark: 85%", accent=True)
with col2:
    defect_rate = oee_df['quality_loss_units'].sum() / (oee_df['good_units'].sum() + oee_df['defective_units'].sum()) * 100
    metric_card("Overall Defect Rate", f"{defect_rate:.2f}%", "Target: below 1.5%",
                accent=(defect_rate >= 1.5))
with col3:
    open_capa = (capa_df["capa_status"] == "Open").sum()
    metric_card("Open CAPA Issues", open_capa, "Needs corrective action", accent=True)
with col4:
    avg_cpk = capability_df["cpk"].mean()
    metric_card("Avg Process Cpk", f"{avg_cpk:.2f}", "Six Sigma capability (>1.33 = capable)")

st.write("")
st.write("")

col_left, col_right = st.columns(2)
with col_left:
    section_header("OEE Breakdown")
    breakdown = pd.Series({
        "Availability": oee_df["availability"].mean() * 100,
        "Performance": oee_df["performance"].mean() * 100,
        "Quality": oee_df["quality"].mean() * 100,
    })
    st.bar_chart(breakdown, color=["#F5A623"])

with col_right:
    section_header("OEE by Production Line")
    by_line = oee_df.groupby("line")["oee"].mean() * 100
    st.bar_chart(by_line, color=["#2DD4BF"])

st.write("")
st.markdown("---")
st.write("")

section_header("🔴 High Priority CAPA Issues", "Recurring defect patterns needing corrective action")
high_priority = capa_df[(capa_df["priority"] == "High") & (capa_df["capa_status"] != "Closed")]

if len(high_priority) > 0:
    for _, row in high_priority.iterrows():
        st.markdown(f"""
        <div class="alert-card critical">
            <b>{row['line']} — {row['root_cause_category']}</b>
            <span style="color:{TEXT_MUTED}; font-size:12px;"> ({row['capa_status']})</span><br>
            <span style="color:{TEXT_MUTED}; font-size:13px;">
                {row['occurrence_count']} occurrences · {row['recommended_action']}
            </span>
        </div>
        """, unsafe_allow_html=True)
else:
    st.markdown('<div class="alert-card ok">✅ No open high-priority CAPA issues.</div>', unsafe_allow_html=True)

st.write("")
st.caption("Use the sidebar to explore: OEE & Loss Analysis, Downtime Cause Prediction, "
           "Cycle Time Analysis, Quality Control (SPC/Six Sigma), and CAPA Tracker.")
