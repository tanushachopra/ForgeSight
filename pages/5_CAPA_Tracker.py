import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from utils import load_capa_log
from theme import inject_custom_css, metric_card, section_header, page_header, TEXT_MUTED

st.set_page_config(page_title="CAPA Tracker", page_icon="📋", layout="wide")
inject_custom_css()
page_header("📋", "CAPA Tracker",
            "Corrective and Preventive Action tracking — recurring defect patterns grouped by "
            "line and ML-classified root cause, prioritized and tracked to closure.")

capa_df = load_capa_log()

col1, col2, col3, col4 = st.columns(4)
with col1:
    metric_card("Total CAPA Issues", len(capa_df))
with col2:
    open_count = (capa_df["capa_status"] == "Open").sum()
    metric_card("Open", open_count, accent=True)
with col3:
    in_progress = (capa_df["capa_status"] == "In Progress").sum()
    metric_card("In Progress", in_progress)
with col4:
    closed = (capa_df["capa_status"] == "Closed").sum()
    metric_card("Closed", closed)

st.write("")
col_left, col_right = st.columns(2)
with col_left:
    section_header("Issues by Priority")
    by_priority = capa_df["priority"].value_counts().reindex(["High", "Medium", "Low"])
    st.bar_chart(by_priority, color=["#F87171"])
with col_right:
    section_header("Issues by Root Cause")
    by_cause = capa_df.groupby("root_cause_category")["occurrence_count"].sum()
    st.bar_chart(by_cause, color=["#2DD4BF"])

st.write("")
st.markdown("---")
st.write("")

section_header("CAPA Log", "Full list of tracked issues with recommended actions")

col1, col2 = st.columns(2)
with col1:
    status_filter = st.multiselect("Filter by Status", options=capa_df["capa_status"].unique(),
                                    default=list(capa_df["capa_status"].unique()))
with col2:
    priority_filter = st.multiselect("Filter by Priority", options=["High", "Medium", "Low"],
                                      default=["High", "Medium", "Low"])

filtered = capa_df[
    capa_df["capa_status"].isin(status_filter) & capa_df["priority"].isin(priority_filter)
].sort_values("occurrence_count", ascending=False)

for _, row in filtered.iterrows():
    status_color = "ok" if row["capa_status"] == "Closed" else "critical"
    st.markdown(f"""
    <div class="alert-card {status_color}">
        <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap;">
            <div style="flex:2; min-width:250px;">
                <b>{row['line']} — {row['root_cause_category']}</b>
                <span style="background:#F5A62322; color:#F5A623; padding:2px 8px; border-radius:6px;
                             font-size:11px; font-weight:700; margin-left:8px;">{row['priority']}</span>
                <span style="background:#2DD4BF22; color:#2DD4BF; padding:2px 8px; border-radius:6px;
                             font-size:11px; font-weight:700; margin-left:4px;">{row['capa_status']}</span><br>
                <span style="color:{TEXT_MUTED}; font-size:13px;">
                    {row['occurrence_count']} occurrences · First seen {row['first_occurred'].date()}
                </span><br>
                <span style="color:{TEXT_MUTED}; font-size:13px;">Action: {row['recommended_action']}</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
