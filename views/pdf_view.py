import streamlit as st
from PIL import Image
from controllers.pdf_controller import init_pdf_state, reset_pdf_state, store_report_context, extract_pdf_text, explain_report, ask_pdf_followup
from utils.pdf_validation import MAX_REPORT_CHARS, PdfValidationError
from llm.gemini_llm import StreamError, StreamInterruptedError, ERROR_RESPONSE, AUTH_ERROR_RESPONSE

STREAM_ERROR_MESSAGE = (
    "We're having trouble reaching the model. Please try again shortly."
)

STREAM_AUTH_ERROR_MESSAGE = (
    "Your API key is missing or invalid. Please check your provider configuration."
)

STREAM_INTERRUPTED_MESSAGE = (
    "The response was interrupted partway through. "
    "Please try again — partial answers should not be treated as complete."
)


def _render_streaming_answer(response) -> str:
    """Render response (stream or string) and return the full text.

    Checks for the ERROR_RESPONSE and AUTH_ERROR_RESPONSE markers in both
    strings and streams. StreamError / StreamInterruptedError propagate out,
    so the caller can render st.error() and avoid saving errors to history.
    """
    if isinstance(response, str):
        if response == ERROR_RESPONSE:
            raise StreamError("LLM returned error marker string")
        if response == AUTH_ERROR_RESPONSE:
            raise StreamError(AUTH_ERROR_RESPONSE)
        with st.chat_message("assistant"):
            st.markdown(response)
        return response

    def _wrap_stream(stream):
        for chunk in stream:
            if chunk == ERROR_RESPONSE:
                raise StreamError("Stream yielded error marker chunk")
            if chunk == AUTH_ERROR_RESPONSE:
                raise StreamError(AUTH_ERROR_RESPONSE)
            yield chunk

    with st.chat_message("assistant"):
        full_text = st.write_stream(_wrap_stream(response))
    return full_text or ""


def render_pdf_view():
    """Render Medical Report Explanation interface."""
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
        store_report_context(report)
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
                    try:
                        explanation = explain_report(report_text, stream=True)
                        answer = _render_streaming_answer(explanation)
                        # PDF-specific completion: append assistant message once
                        st.session_state.report_messages.append(
                            {"role": "assistant", "content": answer}
                        )
                    except StreamInterruptedError as exc:
                        st.error(STREAM_INTERRUPTED_MESSAGE)
                        if exc.partial_text:
                            st.caption(
                                "Partially streamed content before interruption:"
                            )
                            st.markdown(exc.partial_text)
                        answer = exc.partial_text
                    except StreamError as exc:
                        if str(exc) == AUTH_ERROR_RESPONSE:
                            st.error(STREAM_AUTH_ERROR_MESSAGE)
                        else:
                            st.error(STREAM_ERROR_MESSAGE)
                        answer = ""
                st.rerun()
        else:
            # Display existing messages
            for msg in st.session_state.report_messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            if st.session_state.report_messages:
                if q := st.chat_input("Ask a follow-up question..."):
                    try:
                        ans = ask_pdf_followup(q, stream=True)
                        answer = _render_streaming_answer(ans)
                    except StreamInterruptedError as exc:
                        st.error(STREAM_INTERRUPTED_MESSAGE)
                        if exc.partial_text:
                            st.caption(
                                "Partially streamed content before interruption:"
                            )
                            st.markdown(exc.partial_text)
                        answer = exc.partial_text
                    except StreamError as exc:
                        if str(exc) == AUTH_ERROR_RESPONSE:
                            st.error(STREAM_AUTH_ERROR_MESSAGE)
                        else:
                            st.error(STREAM_ERROR_MESSAGE)
                        answer = ""
                    else:
                        # PDF-specific completion: append assistant message once
                        st.session_state.report_messages.append(
                            {"role": "assistant", "content": answer}
                        )
                st.rerun()
            elif q := st.chat_input("Ask a follow-up question..."):
                ask_pdf_followup(q, stream=True)
                st.rerun()
    else:
        reset_pdf_state()