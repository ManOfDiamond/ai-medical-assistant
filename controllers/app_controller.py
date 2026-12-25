import os
import streamlit as st
from utils import storage
from utils.storage import load_data, DATA_FILE, load_sessions, get_active_session


def init_app_state():
    """Initialize application session state variables."""
    if "chat_sessions" not in st.session_state:
        data, warning = load_sessions()
        st.session_state.chat_sessions = data
        st.session_state.chat_storage_warning = warning

    if "messages" not in st.session_state:
        st.session_state.messages = list(get_active_session(st.session_state.chat_sessions)["messages"])

    if "severity_trend" not in st.session_state:
        st.session_state.severity_trend = load_data()

    if "symptom_intake" not in st.session_state:
        st.session_state.symptom_intake = {}


def clear_all_data():
    """Permanently delete chat history, severity trend, and saved data files."""
    chat_file = storage.CHAT_FILE
    for path in (DATA_FILE, chat_file, chat_file + ".bak", chat_file + ".tmp"):
        if os.path.exists(path):
            os.remove(path)
    st.session_state.chat_sessions, _ = load_sessions()
    get_active_session(st.session_state.chat_sessions)
    st.session_state.messages = []
    st.session_state.severity_trend = []
    st.session_state.symptom_intake = {}
