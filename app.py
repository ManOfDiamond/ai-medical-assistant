
import os

import streamlit as st
from dotenv import load_dotenv

from controllers.app_controller import init_app_state
from views.sidebar import render_sidebar

# ---------- LOAD ENV ----------
load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    st.error("❌ GEMINI_API_KEY not found in .env file")
    st.stop()

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="AI Medical Assistant",
    page_icon="🩺",
    layout="centered"
)

# ---------- INITIALIZE APPLICATION ----------
init_app_state()

# ---------- HERO HEADER ----------
st.markdown(
    """
    <div style="padding:24px;border-radius:14px;
    background:linear-gradient(90deg,#2E86AB,#1B4F72);
    color:white">
    <h1>🩺 AI Medical Assistant</h1>
    <p>Expert medical guidance • Health analytics • Privacy-first</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- SIDEBAR ----------
page = render_sidebar()

# ---------- FOOTER ----------
st.markdown("---")
st.caption(
    "⚠️ This application is for educational purposes only and does not replace professional medical advice."
)

# ---------- DELEGATE TO VIEWS ----------
if page == "Medical Assistant":
    from views.chat_view import render_chat_view
    render_chat_view()

elif page == "Health Dashboard":
    from views.dashboard_view import render_dashboard_view
    render_dashboard_view()

elif page == "Medical Report Explainer":
    from views.pdf_view import render_pdf_view
    render_pdf_view()

# ---------- FOOTER ----------
st.markdown("---")
st.caption(
    "⚠️ This application is for educational purposes only and does not replace professional medical advice."
)
