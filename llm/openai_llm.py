"""OpenAI provider implementing the common LLM interface."""

import os

try:
    import openai
except ImportError:  # pragma: no cover - openai is a listed dependency
    openai = None


DEFAULT_OPENAI_MODEL = "gpt-3.5-turbo"
ERROR_RESPONSE = "An error occurred while generating the response."
EMPTY_RESPONSE = "I couldn’t generate a proper response. Please try rephrasing."


def _get_api_key() -> str:
    """Resolve OPENAI_API_KEY from Streamlit secrets or environment variables."""
    import streamlit as st

    try:
        key = st.secrets["OPENAI_API_KEY"]
        if key:
            return key
    except Exception:
        pass

    key = os.getenv("OPENAI_API_KEY")
    if key:
        return key
    raise ValueError("OPENAI_API_KEY is missing.")


def _build_messages(system_prompt, messages) -> list:
    """Validate and build the OpenAI chat message list."""
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError("system_prompt must be a non-empty string.")
    if not isinstance(messages, list):
        raise ValueError("messages must be a list of message dicts.")

    openai_messages = [{"role": "system", "content": system_prompt}]
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Each message must be a dict with 'role' and 'content'.")
        role = msg.get("role")
        content = msg.get("content")
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"Unsupported message role: {role!r}")
        if not isinstance(content, str):
            raise ValueError("Message 'content' must be a string.")
        openai_messages.append({"role": role, "content": content})

    return openai_messages


def _stream_chunks(client, openai_messages):
    """Yield text chunks from a streaming OpenAI response."""
    try:
        response = client.chat.completions.create(
            model=DEFAULT_OPENAI_MODEL,
            messages=openai_messages,
            stream=True,
        )
        emitted = False
        for chunk in response:
            delta = getattr(chunk.choices[0], "delta", None)
            if delta and getattr(delta, "content", None):
                emitted = True
                yield delta.content
        if not emitted:
            yield EMPTY_RESPONSE
    except Exception:
        yield ERROR_RESPONSE


def openai_response(system_prompt, messages, image=None, stream=False):
    """Generate a response using OpenAI.

    Args:
        system_prompt: The system prompt/instructions.
        messages: Conversation history as list of {"role": ..., "content": ...}.
        image: Image input is NOT supported by OpenAI provider; raise ValueError if provided.
        stream: If True, returns a generator of text chunks.

    Returns:
        String response or generator of chunks when stream=True.

    Raises:
        ValueError: If image input is provided (not supported) or configuration is missing.
        Exception: For API/runtime errors.
    """
    # Explicitly reject image input - OpenAI provider does not support images
    if image is not None:
        raise ValueError("OpenAI provider does not support image input.")

    openai_messages = _build_messages(system_prompt, messages)

    client = openai.OpenAI(api_key=_get_api_key())

    if stream:
        return _stream_chunks(client, openai_messages)

    response = client.chat.completions.create(
        model=DEFAULT_OPENAI_MODEL,
        messages=openai_messages,
    )
    text = getattr(response.choices[0].message, "content", None)
    if not text:
        return EMPTY_RESPONSE
    return text.strip()
