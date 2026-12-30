import streamlit as st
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
    so the caller can store the error for display and avoid saving it to history.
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


def _store_stream_error(exc):
    """Keep the failure for the next run, since st.rerun() clears what is on screen."""
    if isinstance(exc, StreamInterruptedError):
        message = STREAM_INTERRUPTED_MESSAGE
    elif str(exc) == AUTH_ERROR_RESPONSE:
        message = STREAM_AUTH_ERROR_MESSAGE
    else:
        message = STREAM_ERROR_MESSAGE
    st.session_state.pdf_stream_error = (message, getattr(exc, "partial_text", ""))


def _render_stream_error():
    """Show a stored failure once, without adding it to the history."""
    if error := st.session_state.pop("pdf_stream_error", None):
        message, partial_text = error
        st.error(message)
        if partial_text:
            st.caption("Partially streamed content before interruption:")
            st.markdown(partial_text)


def render_pdf_view():
    """Render Medical Report Explanation interface."""
    st.subheader("📄 Medical Report Explanation")

    init_pdf_state()

    uploaded_file = st.file_uploader("Upload PDF report", type="pdf", key=f"report_{st.session_state.widget_scope}")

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
                    except StreamError as exc:
                        _store_stream_error(exc)
                st.rerun()
        else:
            # Display existing messages
            for msg in st.session_state.report_messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            question_key = f"question_{st.session_state.widget_scope}"
            if q := st.chat_input("Ask a follow-up question...", key=question_key):
                try:
                    ans = ask_pdf_followup(q, stream=True)
                    answer = _render_streaming_answer(ans)
                except StreamError as exc:
                    _store_stream_error(exc)
                else:
                    # PDF-specific completion: append assistant message once
                    st.session_state.report_messages.append(
                        {"role": "assistant", "content": answer}
                    )
                st.rerun()

        _render_stream_error()
    else:
        reset_pdf_state()