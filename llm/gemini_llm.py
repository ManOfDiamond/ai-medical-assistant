"""Gemini provider implementing the common LLM interface."""

import os
import time

import google.generativeai as genai
import streamlit as st


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
ERROR_RESPONSE = "An error occurred while generating the response."
EMPTY_RESPONSE = "I couldn't generate a proper response. Please try rephrasing."
MAX_RETRIES = 3
MAX_BACKOFF_DELAY = 60  # seconds


class StreamError(Exception):
    """Raised when a Gemini stream fails and the UI must surface a friendly error.

    Error markers are never yielded as normal text chunks, so they cannot be
    rendered by ``st.write_stream()`` or saved as a completed assistant response.
    """


class StreamInterruptedError(StreamError):
    """Raised when streaming fails after at least one chunk was delivered.

    Carries the partial text already streamed. Never retried and never followed
    by another provider, so incomplete medical content is not silently completed.
    """

    def __init__(self, partial_text: str = ""):
        self.partial_text = partial_text
        super().__init__("The response was interrupted while streaming.")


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


def _is_transient_error(exc: Exception) -> bool:
    """Check if an exception is transient and suitable for retry."""
    msg = str(exc).lower()
    transient_keywords = [
        "429",
        "rate limit",
        "timeout",
        "connection error",
        "network error",
        "server unavailable",
        "overloaded",
        "try again",
    ]
    return any(keyword in msg for keyword in transient_keywords)


def _get_backoff_delay(attempt: int) -> float:
    """Calculate exponential backoff delay."""
    delay = 2 ** attempt  # 1, 2, 4 seconds
    return min(delay, MAX_BACKOFF_DELAY)


def _stream_chunks(model, parts):
    """Yield text chunks from a streaming Gemini response."""
    response = model.generate_content(parts, stream=True)
    emitted = False
    for chunk in response:
        text = getattr(chunk, "text", None)
        if text:
            emitted = True
            yield text
    if not emitted:
        yield EMPTY_RESPONSE


def _stream_with_retry(model, parts):
    """Stream Gemini chunks with exponential backoff for transient errors.

    Rules:
    1. Transient error before any chunk is delivered -> retry with backoff.
    2. Error after at least one chunk is delivered -> stop immediately.
       No retry, no fallback provider (partial medical content must not be
       completed or replaced by another provider).
    3. Permanent error (invalid API key, 401/403) -> never retry.
    4. Retries exhausted before content -> signal StreamError to the caller.
    5. Completed with nothing emitted -> EMPTY_RESPONSE.
    """
    last_exception = None
    for attempt in range(MAX_RETRIES + 1):
        emitted = False
        partial_chunks: list[str] = []
        try:
            response = model.generate_content(parts, stream=True)
            for chunk in response:
                text = getattr(chunk, "text", None)
                if not text:
                    continue
                emitted = True
                partial_chunks.append(text)
                yield text

            # Stream completed normally.
            if not emitted:
                yield EMPTY_RESPONSE
            return

        except StreamError:
            # Signaled errors (e.g. interruption) propagate as-is.
            raise
        except Exception as exc:
            last_exception = exc
            if emitted:
                # Partial content already delivered: do not retry and do not
                # let another provider append to an incomplete medical answer.
                raise StreamInterruptedError("".join(partial_chunks)) from exc

            if not _is_transient_error(exc):
                # Permanent failure (invalid API key, 401/403, bad input).
                # Never retry; let the caller/router surface it.
                raise StreamError(str(exc)) from exc

            if attempt < MAX_RETRIES:
                time.sleep(_get_backoff_delay(attempt))
                continue

    # Retries exhausted on a transient error before any content was delivered.
    raise StreamError(
        str(last_exception) if last_exception else "The streaming request failed."
    )


def gemini_response(system_prompt, messages, image=None, stream=False):
    """Generate a response using Gemini.

    Args:
        system_prompt: The system prompt/instructions.
        messages: Conversation history as list of {"role": ..., "content": ...}.
        image: Optional PIL Image object for multimodal input.
        stream: If True, returns a generator of text chunks.

    Returns:
        String response or generator of chunks when stream=True.

    Raises:
        ValueError: For configuration errors such as a missing API key.
        StreamError: When a streaming request fails (permanent error or
            retries exhausted). The UI must surface these as st.error().
    """
    parts = _build_parts(system_prompt, messages, image=image)

    try:
        genai.configure(api_key=_get_api_key())
        model = genai.GenerativeModel(DEFAULT_GEMINI_MODEL)

        if stream:
            return _stream_with_retry(model, parts)

        response = model.generate_content(parts, generation_config={})
        if not response or not getattr(response, "text", None):
            return EMPTY_RESPONSE
        return response.text.strip()

    except ValueError as ve:
        # Re-raise configuration errors for streaming so they are surfaced eagerly.
        # For non-streaming, return ERROR_RESPONSE to maintain existing contract.
        if stream:
            raise ve
        return ERROR_RESPONSE
    except StreamError:
        raise
    except Exception as exc:
        raise StreamError(str(exc)) from exc
