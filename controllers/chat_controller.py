import re
import streamlit as st
from utils.symptoms import red_flag, extract_symptoms
from utils.storage import save_data
from prompts.system_prompt import SYSTEM_PROMPT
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


def handle_retry(image_data=None, stream=False):
    """Handle retry request by regenerating response for previous conversation.

    When ``stream`` is True, returns the generator produced by the LLM router
    instead of appending an assistant message. The view is responsible for
    consuming the stream and saving the accumulated response once complete.
    """
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        st.session_state.messages.pop()

    return get_llm_response(
        SYSTEM_PROMPT,
        _get_llm_messages(st.session_state.messages),
        image_data,
        stream=stream,
    )


def handle_user_message(prompt, image_data=None, stream=False):
    """Process user message, fetch LLM response, extract symptoms, update trend and save data.

    When ``stream`` is True, returns the generator produced by the LLM router
    instead of appending an assistant message. The view is responsible for
    consuming the stream, saving the accumulated response, and running symptom
    extraction once the stream completes. Symptom extraction, trend tracking and
    saving happen only for the completed (non-stream) path so partial streamed
    content is never counted as finished.
    """
    # Append user message to session state with red_flags field
    user_message = {"role": "user", "content": prompt, "red_flags": red_flag(prompt)}
    st.session_state.messages.append(user_message)

    # Streaming: return the generator so the view can render chunks incrementally.
    # Do not append an assistant message or run symptom extraction here.
    if stream:
        return get_llm_response(
            SYSTEM_PROMPT,
            _get_llm_messages(st.session_state.messages),
            image_data,
            stream=True,
        )

    # Non-streaming: preserve existing behavior exactly.
    answer = get_llm_response(
        SYSTEM_PROMPT,
        _get_llm_messages(st.session_state.messages),
        image_data,
    )
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

    symptoms = extract_symptoms(prompt)
    st.session_state.severity_trend.append(len(symptoms))
    save_data(st.session_state.severity_trend)
    _ensure_processed_prompts().add(prompt)
    return answer


def _ensure_processed_prompts() -> set:
    """Return the session-state set of user prompts already processed."""
    if not hasattr(st.session_state, "_processed_user_prompts"):
        st.session_state._processed_user_prompts = set()
    return st.session_state._processed_user_prompts


def handle_stream_complete(
    prompt: str,
    answer: str,
    is_retry: bool = False,
) -> str:
    """Complete post-stream processing for a successful streamed response.

    Runs symptom extraction, updates severity trend, and saves health data
    exactly once — only called after the stream has completed successfully
    and the full assistant answer has been saved to chat history.
    Never called for interrupted or errored responses.

    For retries (``is_retry=True``) of a user prompt whose symptoms were
    already processed, the assistant message is replaced but the health
    dashboard is not double-counted: symptom extraction, severity-trend
    increment, and persistence are skipped for prompts already in
    ``_processed_user_prompts``.
    """
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

    if is_retry and prompt in _ensure_processed_prompts():
        # Retry for an already-processed prompt: do not duplicate health records.
        return answer

    try:
        symptoms = extract_symptoms(prompt)
        st.session_state.severity_trend.append(len(symptoms))
        save_data(st.session_state.severity_trend)
        _ensure_processed_prompts().add(prompt)
    except Exception:
        # Post-response persistence must never prevent the chat history
        # (including emergency red_flags) from re-rendering after st.rerun().
        pass
    return answer
