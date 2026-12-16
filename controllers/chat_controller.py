import streamlit as st
from prompts.system_prompt import SYSTEM_PROMPT
from utils.symptoms import extract_symptoms
from utils.storage import save_data
from llm.router import get_llm_response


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
    st.session_state.messages.append({"role": "user", "content": prompt})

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
