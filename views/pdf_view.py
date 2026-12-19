import streamlit as st
from controllers.pdf_controller import init_pdf_state, reset_pdf_state, extract_pdf_text, explain_report, ask_pdf_followup
from utils.pdf_validation import MAX_REPORT_CHARS, PdfValidationError


def render_pdf_view():
    """Render Medical Report Explainer interface."""
    st.subheader("📄 Medical Report Explanation")

    init_pdf_state()

    uploaded_file = st.file_uploader("Upload PDF report", type="pdf")

    if uploaded_file:
        try:
            report = extract_pdf_text(uploaded_file)
        except PdfValidationError as e:
            st.error(f"❌ {e}")
            reset_pdf_state()
            return
        if report.was_truncated:
            st.warning(
                f"⚠️ This report is long ({report.original_char_count:,} characters). "
                f"Only the first {MAX_REPORT_CHARS:,} characters will be analyzed, "
                "so details later in the report may be missed."
            )
        report_text = report.text

        if not st.session_state.report_messages:
            if st.button("Explain Report"):
                with st.spinner("Analyzing report..."):
                    explain_report(report_text)
                st.rerun()

        for msg in st.session_state.report_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if st.session_state.report_messages:
            if q := st.chat_input("Ask a follow-up question..."):
                ask_pdf_followup(q)
                st.rerun()
    else:
        reset_pdf_state()
