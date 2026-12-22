import os
import streamlit as st
from utils.storage import load_data, DATA_FILE


def init_app_state():
    """Initialize application session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "severity_trend" not in st.session_state:
        st.session_state.severity_trend = load_data()

    if "symptom_intake" not in st.session_state:
        st.session_state.symptom_intake = {}


def clear_all_data():
    """Permanently delete chat history, severity trend, and saved data file."""
    if os.path.exists(DATA_FILE):
        os.remove(DATA_FILE)
    st.session_state.messages = []
    st.session_state.severity_trend = []
    st.session_state.symptom_intake = {}
