"""Gemini provider implementing the common LLM interface."""

import os
import google.generativeai as genai
import streamlit as st


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
ERROR_RESPONSE = "An error occurred while generating the response."
EMPTY_RESPONSE = "I couldn’t generate a proper response. Please try rephrasing."


def _get_api_key() -> str:
    """Resolve GEMINI_API_KEY from Streamlit secrets or environment variables."""
    try:
        key = st.secrets["GEMINI_API_KEY"]
        if key:
            return key
    except Exception:
        pass

    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    raise ValueError("GEMINI_API_KEY is missing.")


def _build_parts(system_prompt, messages, image=None) -> list:
    """Validate prompt/messages and construct ordered content parts for Gemini."""
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError("system_prompt must be a non-empty string.")
    if not isinstance(messages, list):
        raise ValueError("messages must be a list of message dicts.")

    parts = [system_prompt]
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Each message must be a dict with 'role' and 'content'.")
        role = msg.get("role")
        content = msg.get("content")
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"Unsupported message role: {role!r}")
        if not isinstance(content, str):
            raise ValueError("Message 'content' must be a string.")
        if role in ("user", "assistant"):
            parts.append(content)

    if image is not None:
        parts.append(image)
    return parts


def _stream_chunks(model, parts):
    """Yield text chunks from a streaming Gemini response."""
    try:
        response = model.generate_content(parts, stream=True)
        emitted = False
        for chunk in response:
            text = getattr(chunk, "text", None)
            if text:
                emitted = True
                yield text
        if not emitted:
            yield EMPTY_RESPONSE
    except Exception:
        yield ERROR_RESPONSE


def gemini_response(system_prompt, messages, image=None, stream=False):
    """Generate a response using Gemini.

    Args:
        system_prompt: The system prompt/instructions.
        messages: Conversation history as list of {"role": ..., "content": ...}.
        image: Optional PIL Image object for multimodal input.
        stream: If True, returns a generator of text chunks.

    Returns:
        String response or generator of chunks when stream=True.
    """
    parts = _build_parts(system_prompt, messages, image=image)

    try:
        genai.configure(api_key=_get_api_key())
        model = genai.GenerativeModel(DEFAULT_GEMINI_MODEL)

        if stream:
            return _stream_chunks(model, parts)

        response = model.generate_content(parts, generation_config={})
        if not response or not getattr(response, "text", None):
            return EMPTY_RESPONSE

        return response.text.strip()
    except Exception:
        return ERROR_RESPONSE
