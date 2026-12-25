import re
import streamlit as st
from utils.symptoms import red_flag, extract_symptoms
from utils.storage import (
    save_data,
    save_sessions,
    create_session,
    get_active_session,
    set_active_session,
    rename_session,
    delete_session,
    append_message,
    replace_messages,
)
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


SAVE_ERROR_WARNING = "This chat could not be saved to disk. It will be lost when the page reloads."


def _save_chat(update=None):
    """Apply ``update(data, active_id)`` to the saved chat sessions and write
    them to disk. Skips quietly when no session store is loaded, and never
    raises, so a disk problem can't break the chat itself."""
    data = getattr(st.session_state, "chat_sessions", None)
    if data is None:
        return
    try:
        get_active_session(data)
        if update is not None:
            update(data, data["active_id"])
        save_sessions(data)
    except Exception:
        st.session_state.chat_storage_warning = SAVE_ERROR_WARNING


def list_chats() -> list:
    """Return ``(session_id, session)`` pairs, most recently updated first."""
    sessions = st.session_state.chat_sessions["sessions"]
    return sorted(sessions.items(), key=lambda item: item[1]["updated_at"], reverse=True)


def get_active_chat() -> tuple:
    """Return ``(session_id, session)`` for the active chat."""
    data = st.session_state.chat_sessions
    session = get_active_session(data)
    return data["active_id"], session


def _load_active_messages():
    st.session_state.messages = list(get_active_chat()[1]["messages"])


def new_chat():
    """Start a new chat session, reusing the current one if it is still empty."""
    _, session = get_active_chat()
    if session["messages"]:
        _save_chat(lambda data, _sid: create_session(data))
    _load_active_messages()
    st.session_state.symptom_intake = {}


def switch_chat(session_id):
    active_id, _ = get_active_chat()
    _save_chat(lambda data, _sid: set_active_session(data, session_id))
    _load_active_messages()
    if session_id != active_id:
        st.session_state.symptom_intake = {}


def rename_chat(session_id, title):
    _save_chat(lambda data, _sid: rename_session(data, session_id, title))


def delete_chat(session_id):
    active_id, _ = get_active_chat()
    _save_chat(lambda data, _sid: delete_session(data, session_id))
    _load_active_messages()
    if session_id == active_id:
        st.session_state.symptom_intake = {}


def handle_retry(image_data=None, stream=False):
    """Handle retry request by regenerating response for previous conversation.

    When ``stream`` is True, returns the generator produced by the LLM router
    instead of appending an assistant message. The view is responsible for
    consuming the stream and saving the accumulated response once complete.
    """
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        st.session_state.messages.pop()
        _save_chat(lambda data, sid: replace_messages(data, sid, st.session_state.messages))

    return get_llm_response(
        build_system_prompt(symptom_intake=st.session_state.get("symptom_intake")),
        _get_llm_messages(st.session_state.messages),
        image_data,
        stream=stream,
    )


def handle_user_message(prompt, image_data=None, symptom_intake=None, stream=False):
    """Process user message, fetch LLM response, extract symptoms, update trend and save data.

    When ``stream`` is True, returns the generator produced by the LLM router
    instead of appending an assistant message. The view is responsible for
    consuming the stream, saving the accumulated response, and running symptom
    extraction once the stream completes. Symptom extraction, trend tracking and
    saving happen only for the completed (non-stream) path so partial streamed
    content is never counted as finished.
    """
    # Main previously exposed ``stream`` as the third positional argument,
    # while the symptom-intake feature used that position for its dictionary.
    # Accept the former form as well as the merged keyword-based calls.
    if isinstance(symptom_intake, bool) and stream is False:
        stream = symptom_intake
        symptom_intake = None

    if symptom_intake is None:
        symptom_intake = st.session_state.get("symptom_intake")

    # Append user message to session state with red_flags field
    user_message = {"role": "user", "content": prompt, "red_flags": red_flag(prompt)}
    st.session_state.messages.append(user_message)
    _save_chat(lambda data, sid: append_message(data, sid, user_message))

    # Streaming: return the generator so the view can render chunks incrementally.
    # Do not append an assistant message or run symptom extraction here.
    if stream:
        return get_llm_response(
            build_system_prompt(symptom_intake=symptom_intake),
            _get_llm_messages(st.session_state.messages),
            image_data,
            stream=True,
        )

    # Non-streaming: preserve existing behavior exactly.
    answer = get_llm_response(
        build_system_prompt(symptom_intake=symptom_intake),
        _get_llm_messages(st.session_state.messages),
        image_data,
    )
    assistant_message = {"role": "assistant", "content": answer}
    st.session_state.messages.append(assistant_message)
    _save_chat(lambda data, sid: append_message(data, sid, assistant_message))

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
    assistant_message = {"role": "assistant", "content": answer}
    st.session_state.messages.append(assistant_message)
    _save_chat(lambda data, sid: append_message(data, sid, assistant_message))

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
