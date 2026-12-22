import re
import streamlit as st
from utils.symptoms import red_flag, extract_symptoms
from utils.storage import save_data
from prompts.system_prompt import build_system_prompt
from llm.router import get_llm_response


def _get_llm_messages(messages: list) -> list:
    """Convert session-state messages to LLM-ready format, excluding UI metadata.

    Returns a new list of dicts containing only 'role' and 'content'.
    Does not modify the original messages.
    """
    return [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if "role" in m and "content" in m
    ]


def handle_retry(image_data=None):
    """Handle retry request by regenerating response for previous conversation."""
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        st.session_state.messages.pop()

    answer = get_llm_response(
        build_system_prompt(symptom_intake=st.session_state.get("symptom_intake")),
        _get_llm_messages(st.session_state.messages),
        image_data
    )
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
    return answer


def handle_user_message(prompt, image_data=None, symptom_intake=None):
    """Process user message, fetch LLM response, extract symptoms, update trend and save data."""
    if symptom_intake is None:
        symptom_intake = st.session_state.get("symptom_intake")

    # Append user message to session state with red_flags field
    user_message = {"role": "user", "content": prompt, "red_flags": red_flag(prompt)}
    st.session_state.messages.append(user_message)

    # Pass cleaned messages (role + content only) to LLM
    answer = get_llm_response(
        build_system_prompt(symptom_intake=symptom_intake),
        _get_llm_messages(st.session_state.messages),
        image_data
    )

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

    symptoms = extract_symptoms(prompt)
    st.session_state.severity_trend.append(len(symptoms))
    save_data(st.session_state.severity_trend)
    return answer
