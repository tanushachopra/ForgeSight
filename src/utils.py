"""Shared data-loading utilities for all Streamlit pages."""

import pandas as pd
import streamlit as st

DATA_DIR = "data/processed"


@st.cache_data
def load_shift_records():
    return pd.read_csv(f"{DATA_DIR}/shift_records.csv", parse_dates=["date"])


@st.cache_data
def load_oee_data():
    return pd.read_csv(f"{DATA_DIR}/oee_shift_data.csv", parse_dates=["date"])


@st.cache_data
def load_downtime_scored():
    return pd.read_csv(f"{DATA_DIR}/downtime_scored.csv", parse_dates=["date"])


@st.cache_data
def load_cycle_time_scored():
    return pd.read_csv(f"{DATA_DIR}/cycle_time_scored.csv", parse_dates=["date"])


@st.cache_data
def load_defect_records():
    return pd.read_csv(f"{DATA_DIR}/defect_records.csv", parse_dates=["date"])


@st.cache_data
def load_spc_data():
    return pd.read_csv(f"{DATA_DIR}/spc_control_data.csv", parse_dates=["date"])


@st.cache_data
def load_process_capability():
    return pd.read_csv(f"{DATA_DIR}/process_capability.csv")


@st.cache_data
def load_capa_log():
    return pd.read_csv(f"{DATA_DIR}/capa_log.csv", parse_dates=["first_occurred", "last_occurred"])
