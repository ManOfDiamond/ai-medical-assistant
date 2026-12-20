"""Gemini provider implementing the common LLM interface.

Uses the newer ``google.genai`` SDK (google.genai.Client and
client.models.generate_content_stream / generate_content).
"""

import io
import os
import time

import streamlit as st
from google import genai
from google.genai import types


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
ERROR_RESPONSE = "An error occurred while generating the response."
EMPTY_RESPONSE = "I couldn't generate a proper response. Please try rephrasing."
AUTH_ERROR_RESPONSE = "API_KEY_ERROR"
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


class AuthError(StreamError, ValueError):
    """Raised for missing or invalid API keys / authentication failures.

    Inherits from both StreamError (so the UI can catch it) and ValueError
    (so the router can distinguish it from other errors). Never retried.
    """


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


def _image_part(image) -> types.Part:
    """Convert a PIL Image into an inline image Part for the google-genai SDK."""
    fmt = "JPEG" if getattr(image, "format", None) == "JPEG" else "PNG"
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return types.Part.from_bytes(
        data=buffer.getvalue(),
        mime_type=f"image/{fmt.lower()}",
    )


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
        parts.append(_image_part(image))
    return parts


def _is_transient_error(exc: Exception) -> bool:
    """Check if an exception is transient and suitable for retry.

    Prefer status codes and exception types from the Google API client library,
    with message matching as a fallback. Never classify authentication or
    malformed-request errors as transient.
    """
    # Status-code based detection (google.api_core exceptions carry a code attr).
    code = getattr(exc, "code", None)
    if code is not None:
        if code in (429, 502, 503, 504):
            return True
        # 401/403/400 and other client errors are permanent, not transient.
        return False

    # Exception type based detection.
    try:
        from google.api_core import exceptions as api_exceptions
    except Exception:  # pragma: no cover - api_core always installed with genai
        api_exceptions = None

    if api_exceptions is not None:
        transient_types = (
            api_exceptions.TooManyRequests,
            api_exceptions.BadGateway,
            api_exceptions.ServiceUnavailable,
            api_exceptions.GatewayTimeout,
            api_exceptions.DeadlineExceeded,
        )
        if isinstance(exc, transient_types):
            return True
        # 401/403 and other client errors are permanent.
        if isinstance(exc, (api_exceptions.Unauthorized, api_exceptions.Forbidden)):
            return False

    # Message-based fallback detection.
    msg = str(exc).lower()
    transient_keywords = [
        "429",
        "rate limit",
        "502",
        "bad gateway",
        "503",
        "service unavailable",
        "504",
        "gateway timeout",
        "timeout",
        "connection error",
        "network error",
        "server unavailable",
        "overloaded",
        "try again",
    ]
    return any(keyword in msg for keyword in transient_keywords)


def _is_auth_error(exc: Exception) -> bool:
    """Check if an exception is an authentication/authorization failure.

    Never retried; surfaced as API-key/configuration error.
    """
    code = getattr(exc, "code", None)
    if code is not None:
        return code in (401, 403)

    try:
        from google.api_core import exceptions as api_exceptions
    except Exception:  # pragma: no cover - api_core always installed with genai
        api_exceptions = None

    if api_exceptions is not None:
        return isinstance(exc, (api_exceptions.Unauthorized, api_exceptions.Forbidden))

    msg = str(exc).lower()
    auth_keywords = [
        "invalid api key",
        "api key",
        "unauthorized",
        "forbidden",
        "401",
        "403",
        "authentication",
        "credentials",
    ]
    return any(keyword in msg for keyword in auth_keywords)


def _get_backoff_delay(attempt: int) -> float:
    """Calculate exponential backoff delay."""
    delay = 2 ** attempt  # 1, 2, 4 seconds
    return min(delay, MAX_BACKOFF_DELAY)


def _stream_chunks(client, parts):
    """Yield text chunks from a streaming Gemini response."""
    response = client.models.generate_content_stream(
        model=DEFAULT_GEMINI_MODEL,
        contents=parts,
    )
    emitted = False
    for chunk in response:
        text = getattr(chunk, "text", None)
        if text:
            emitted = True
            yield text
    if not emitted:
        yield EMPTY_RESPONSE


def _stream_with_retry(client, parts):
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
            response = client.models.generate_content_stream(
                model=DEFAULT_GEMINI_MODEL,
                contents=parts,
            )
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

        except StreamError as exc:
            # Signaled errors (e.g. interruption) propagate as-is.
            # AuthError is both StreamError and ValueError: surface as
            # AUTH_ERROR_RESPONSE so the UI can show an API-key-specific message.
            if isinstance(exc, AuthError):
                raise StreamError(AUTH_ERROR_RESPONSE) from exc
            raise
        except Exception as exc:
            last_exception = exc
            if emitted:
                # Partial content already delivered: do not retry and do not
                # let another provider append to an incomplete medical answer.
                raise StreamInterruptedError("".join(partial_chunks)) from exc

            if not _is_transient_error(exc):
                # Permanent failure (invalid API key, 401/403, bad input).
                # Never retry. Surface as AUTH_ERROR_RESPONSE if auth-related,
                # otherwise as a generic StreamError.
                if isinstance(exc, AuthError) or _is_auth_error(exc):
                    raise StreamError(AUTH_ERROR_RESPONSE) from exc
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
        client = genai.Client(api_key=_get_api_key())

        if stream:
            return _stream_with_retry(client, parts)

        response = client.models.generate_content(
            model=DEFAULT_GEMINI_MODEL,
            contents=parts,
        )
        if not response or not getattr(response, "text", None):
            return EMPTY_RESPONSE
        return response.text.strip()

    except ValueError as ve:
        # Configuration errors: missing/invalid API key, malformed input.
        # Missing API key: propagate as ValueError for streaming so the router
        # can fall back to the secondary provider (existing project design).
        # For non-streaming, return ERROR_RESPONSE to maintain existing contract.
        # Invalid API key / auth failure: never retried; surface as auth error.
        msg = str(ve).lower()
        # Detect missing/unconfigured key. Handles "GEMINI_API_KEY is missing."
        # and "No Gemini API key" variants from _get_api_key and mocks.
        is_missing_key = (
            ("api key" in msg and "missing" in msg)
            or ("api key" in msg and "no " in msg)
            or ("api_key" in msg and ("missing" in msg or "no " in msg))
        )
        if is_missing_key:
            if stream:
                raise ve
            return ERROR_RESPONSE
        if stream:
            raise AuthError(str(ve)) from ve
        return AUTH_ERROR_RESPONSE
    except StreamError:
        raise
    except Exception as exc:
        raise StreamError(str(exc)) from exc
