import streamlit as st
from prompts.pdf_prompt import PDF_PROMPT
from prompts.pdf_chat_prompt import PDF_CHAT_PROMPT
from llm.router import get_llm_response
from utils.pdf_validation import PdfExtractionResult, process_pdf_upload


def init_pdf_state():
    """Initialize session state for report messages if not present."""
    if "report_messages" not in st.session_state:
        st.session_state.report_messages = []


def reset_pdf_state():
    """Reset report messages when no PDF is uploaded."""
    st.session_state.report_messages = []


def extract_pdf_text(uploaded_file) -> PdfExtractionResult:
    """Validate and extract (possibly truncated) text. Raises PdfValidationError."""
    return process_pdf_upload(uploaded_file.name, uploaded_file.getvalue())


def explain_report(report_text: str):
    """Generate initial explanation for uploaded report text."""
    history = [{"role": "user", "content": report_text}]
    explanation = get_llm_response(PDF_PROMPT, history)
    st.session_state.report_messages = [
        {"role": "assistant", "content": explanation}
    ]
    return explanation


def ask_pdf_followup(question: str):
    """Process follow-up question regarding the uploaded medical report."""
    st.session_state.report_messages.append(
        {"role": "user", "content": question}
    )
    ans = get_llm_response(
        PDF_CHAT_PROMPT,
        st.session_state.report_messages
    )
    st.session_state.report_messages.append(
        {"role": "assistant", "content": ans}
    )
    return ans
