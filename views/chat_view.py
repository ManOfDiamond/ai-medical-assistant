import streamlit as st
from PIL import Image
from controllers.chat_controller import handle_retry, handle_user_message, handle_stream_complete, get_active_chat
from utils.storage import export_markdown, export_json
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

    Checks for the ERROR_RESPONSE marker in both strings and streams.
    StreamError / StreamInterruptedError propagate out, so the caller
    can render st.error() and avoid saving errors to history.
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


def _render_download_summary():
    """Offer the active conversation as Markdown or JSON."""
    _, session = get_active_chat()
    file_stem = f"chat-summary-{session['created_at'][:10]}"
    st.markdown("**📥 Download Summary**")
    md_col, json_col, _ = st.columns([0.3, 0.3, 0.4])
    with md_col:
        st.download_button(
            "Markdown (.md)",
            data=export_markdown(session),
            file_name=f"{file_stem}.md",
            mime="text/markdown",
        )
    with json_col:
        st.download_button(
            "JSON (.json)",
            data=export_json(session),
            file_name=f"{file_stem}.json",
            mime="application/json",
        )


def _render_symptom_intake():
    """Render the optional structured symptom intake form."""
    with st.expander("Optional symptom intake", expanded=False):
        st.caption("Add context for more relevant responses. You can also chat normally without completing this form.")
        with st.form("symptom_intake_form"):
            primary_symptom = st.text_input("Primary symptom")
            duration = st.text_input("Symptom duration", placeholder="e.g. 2 days")
            severity = st.slider(
                "Symptom severity",
                min_value=1,
                max_value=10,
                value=1,
                step=1,
            )
            st.caption("1 = Mild · 10 = Severe")
            age_group = st.selectbox(
                "Age group",
                ["Not provided", "Child", "Teenager", "Adult", "Older adult"],
            )
            medical_conditions = st.text_area("Existing medical conditions")
            additional_context = st.text_area("Relevant additional context")

            if st.form_submit_button("Save symptom details"):
                st.session_state.symptom_intake = {
                    "primary_symptom": primary_symptom,
                    "duration": duration,
                    "severity": severity,
                    "age_group": "" if age_group == "Not provided" else age_group,
                    "medical_conditions": medical_conditions,
                    "additional_context": additional_context,
                }
                st.success("Symptom details saved for this chat.")


def render_chat_view():
    """Render Medical Consultant Chat interface."""
    st.subheader("🧠 Medical Consultant Chat")

    # Restore original medical-use disclaimer from PR #14
    st.warning(
        "⚠️ **Disclaimer:** This app is for educational purposes only and does not replace professional medical advice. In case of emergency, call your local emergency number immediately."
    )

    _render_symptom_intake()

    storage_warning = st.session_state.pop("chat_storage_warning", None)
    if storage_warning:
        st.warning(storage_warning)

    # Show chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            # Always render the original user message using st.markdown()
            st.markdown(msg["content"])
            # If red_flags exist, display a separate emergency alert
            if msg.get("red_flags"):
                red_flags_str = ", ".join(msg["red_flags"])
                st.error(
                    f"🚨 **EMERGENCY:** Detected: {red_flags_str}. "
                    "Call your local emergency services now; don't wait for this chat."
                )

    if st.session_state.messages:
        _render_download_summary()

    col1, col2, _ = st.columns([0.25, 0.1, 0.7])

    image_data = None
    with col1:
        with st.popover("📎 Add Image"):
            uploaded_image = st.file_uploader(
                "Upload image",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed"
            )
            if uploaded_image:
                image_data = Image.open(uploaded_image)
                st.image(image_data, width=200)

    retry = False
    with col2:
        if st.session_state.messages and st.button("↺"):
            retry = True

    if retry:
        generator = handle_retry(image_data, stream=True)
        try:
            answer = _render_streaming_answer(generator)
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
            # Retry: the user message is already the last user message in history.
            user_prompt = next(
                (m["content"] for m in reversed(st.session_state.messages)
                 if m["role"] == "user"),
                "",
            )
            answer = handle_stream_complete(
                user_prompt, answer, is_retry=True
            )
        st.rerun()

    if prompt := st.chat_input("Describe your symptoms..."):
        with st.chat_message("user"):
            st.markdown(prompt)

        generator = handle_user_message(prompt, image_data, stream=True)
        try:
            answer = _render_streaming_answer(generator)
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
            answer = handle_stream_complete(prompt, answer)

        st.rerun()
