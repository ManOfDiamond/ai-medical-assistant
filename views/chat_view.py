import streamlit as st
from PIL import Image
from controllers.chat_controller import handle_retry, handle_user_message


def _render_symptom_intake():
    """Render the optional structured symptom intake form."""
    with st.expander("Optional symptom intake", expanded=False):
        st.caption("Add context for more relevant responses. You can also chat normally without completing this form.")
        with st.form("symptom_intake_form"):
            primary_symptom = st.text_input("Primary symptom")
            duration = st.text_input("Symptom duration", placeholder="e.g. 2 days")
            severity = st.selectbox(
                "Severity",
                ["Not provided", 1, 2, 3, 4, 5],
            )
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
                    "severity": "" if severity == "Not provided" else severity,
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
        with st.spinner("Generating response..."):
            handle_retry(image_data)
        st.rerun()

    if prompt := st.chat_input("Describe your symptoms..."):
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.spinner("Analyzing..."):
            answer = handle_user_message(
                prompt,
                image_data,
                st.session_state.get("symptom_intake"),
            )
            with st.chat_message("assistant"):
                st.markdown(answer)

        st.rerun()
