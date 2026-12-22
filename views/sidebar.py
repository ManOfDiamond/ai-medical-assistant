import streamlit as st
from controllers.app_controller import clear_all_data


@st.dialog("⚠️ Delete All Data?")
def _clear_all_data_dialog():
    st.warning("This will permanently delete chat history and dashboard data.")
    if st.button("Yes, Delete Everything", type="primary"):
        clear_all_data()
        st.rerun()


def render_sidebar():
    """Render application sidebar and return selected page name."""
    st.sidebar.markdown("## 🩺 AI Medical Assistant")

    if st.sidebar.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.symptom_intake = {}
        st.rerun()

    st.sidebar.markdown("---")

    st.sidebar.markdown("## 🧭 Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Medical Assistant", "Health Dashboard", "Medical Report Explainer"],
        label_visibility="collapsed"
    )

    st.sidebar.markdown("---")

    st.sidebar.markdown("## ⚙️ Controls")

    if st.sidebar.button("🗑️ Clear All Data", use_container_width=True):
        _clear_all_data_dialog()

    st.sidebar.markdown("---")
    st.sidebar.info("⚠️ Educational use only")

    return page
