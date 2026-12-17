import re
import streamlit as st
from utils.symptoms import red_flag, extract_symptoms
from utils.storage import save_data
from prompts.system_prompt import SYSTEM_PROMPT
from llm.router import get_llm_response


# Emergency disclaimer text (restored from original PR #14)
EMERGENCY_DISCLAIMER = (
    "⚠️ **EMERGENCY**: If you are experiencing chest pain, "
    "difficulty breathing, or any life-threatening symptoms, "
    "call emergency services immediately."
)


def _check_and_store_red_flags(prompt: str, messages: list) -> list:
    """Detect emergency red flags in user prompt and append alert to the latest user message."""
    found = red_flag(prompt)
    if found:
        # Store emergency alert in the most recent user message content
        if messages and messages[-1]["role"] == "user":
            # Append emergency alert inline to the user message
            original = messages[-1]["content"]
            messages[-1]["content"] = original + " " + EMERGENCY_DISCLAIMER
    return found


def handle_retry(image_data=None):
    """Handle retry request by regenerating response for previous conversation."""
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        st.session_state.messages.pop()

    answer = get_llm_response(
        SYSTEM_PROMPT,
        st.session_state.messages,
        image_data
    )
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
    return answer


def handle_user_message(prompt, image_data=None):
    """Process user message, fetch LLM response, extract symptoms, update trend and save data."""
    # Append user message to session state
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Detect emergency red flags and store alert in the user message
    _check_and_store_red_flags(prompt, st.session_state.messages)

    answer = get_llm_response(
        SYSTEM_PROMPT,
        st.session_state.messages,
        image_data
    )

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

    symptoms = extract_symptoms(prompt)
    st.session_state.severity_trend.append(len(symptoms))
    save_data(st.session_state.severity_trend)
    return answer
