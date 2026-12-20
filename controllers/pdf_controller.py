"""PDF controller for the Medical Report Explainer."""

import streamlit as st
from prompts.pdf_prompt import PDF_PROMPT
from prompts.pdf_chat_prompt import build_pdf_chat_prompt
from llm.router import get_llm_response
from utils.pdf_validation import PdfExtractionResult, process_pdf_upload


def init_pdf_state():
    """Initialize session state for report messages if not present."""
    if "report_messages" not in st.session_state:
        st.session_state.report_messages = []
    if "report_text" not in st.session_state:
        st.session_state.report_text = ""
        st.session_state.report_was_truncated = False


def reset_pdf_state():
    """Reset report messages and stored report text (no PDF, or failed validation)."""
    st.session_state.report_messages = []
    st.session_state.report_text = ""
    st.session_state.report_was_truncated = False


def store_report_context(report: PdfExtractionResult):
    """Keep the validated (possibly truncated) report text for follow-up questions."""
    st.session_state.report_text = report.text
    st.session_state.report_was_truncated = report.was_truncated


def extract_pdf_text(uploaded_file) -> PdfExtractionResult:
    """Validate and extract (possibly truncated) text. Raises PdfValidationError."""
    return process_pdf_upload(uploaded_file.name, uploaded_file.getvalue())


def explain_report(report_text: str, stream=False):
    """Generate initial explanation for uploaded report text.

    If ``stream`` is True, returns a generator of chunks; otherwise returns
    the full response string.

    Existing behaviour is preserved when ``stream=False`` (default).
    """
    history = [{"role": "user", "content": report_text}]
    explanation = get_llm_response(PDF_PROMPT, history, stream=stream)
    if stream:
        return explanation
    st.session_state.report_messages = [
        {"role": "assistant", "content": explanation}
    ]
    return explanation


def ask_pdf_followup(question: str, stream=False):
    """Process follow-up question regarding the uploaded medical report.

    If ``stream`` is True, returns a generator of chunks; otherwise returns
    the full response string.

    Existing behaviour is preserved when ``stream=False`` (default).
    """
    st.session_state.report_messages.append(
        {"role": "user", "content": question}
    )
    prompt = build_pdf_chat_prompt(
        st.session_state.get("report_text", ""),
        was_truncated=st.session_state.get("report_was_truncated", False),
    )
    ans = get_llm_response(
        prompt,
        st.session_state.report_messages,
        stream=stream,
    )
    if stream:
        return ans
    st.session_state.report_messages.append(
        {"role": "assistant", "content": ans}
    )
    return ans