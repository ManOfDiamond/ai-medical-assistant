
"""
LLM router: provider selection and automatic fallback.

Supports multiple providers (gemini, openai) with configurable primary selection
and automatic fallback to the secondary provider when the primary fails or is
unconfigured.
"""

import os

from llm.gemini_llm import gemini_response, ERROR_RESPONSE, AUTH_ERROR_RESPONSE, AuthError, StreamInterruptedError
from llm.openai_llm import openai_response


# Provider registry: name -> callable implementing generate(system_prompt, messages, image, stream)
_PROVIDERS = {
    "gemini": gemini_response,
    "openai": openai_response,
}

# Deterministic fallback order
_FALLBACK_ORDER = ["gemini", "openai"]


def _resolve_provider() -> str:
    """Resolve the primary provider from the environment variable."""
    val = os.getenv("LLM_PROVIDER", "gemini").strip().lower()

    if val not in _PROVIDERS:
        raise ValueError(
            f"Unsupported LLM provider '{val}' in LLM_PROVIDER. "
            f"Supported providers: {', '.join(sorted(_PROVIDERS.keys()))}"
        )

    return val


def get_llm_response(
    system_prompt,
    messages,
    image=None,
    stream=False,
    provider=None,
):
    """Route an LLM request to the configured provider with automatic fallback.

    Args:
        system_prompt: The system prompt/instructions.
        messages: Conversation history as a list of messages.
        image: Optional PIL Image object.
        stream: If True, return a generator of text chunks.
        provider: Primary provider override or None to use the environment.

    Returns:
        String response or generator of chunks when stream=True.
    """

    if provider:
        if provider not in _PROVIDERS:
            raise ValueError(f"Unsupported LLM provider: {provider!r}")

        ordered = [provider] + [
            p for p in _FALLBACK_ORDER if p != provider
        ]
    else:
        primary = _resolve_provider()
        ordered = [primary] + [
            p for p in _FALLBACK_ORDER if p != primary
        ]

    for candidate in ordered:
        if candidate not in _PROVIDERS:
            continue

        try:
            result = _PROVIDERS[candidate](
                system_prompt,
                messages,
                image=image,
                stream=stream,
            )

            if isinstance(result, str) and result == ERROR_RESPONSE:
                continue

            if stream and hasattr(result, "__iter__") and not isinstance(result, str):
                return _stream_with_fallback(
                    result,
                    candidate,
                    system_prompt,
                    messages,
                    image,
                )

            return result

        except AuthError:
            # Authentication/configuration failure: do not retry or fallback.
            # Preserve the distinction between auth errors and transient errors.
            if stream:
                return iter([AUTH_ERROR_RESPONSE])
            return AUTH_ERROR_RESPONSE

        except ValueError:
            # Configuration errors or unsupported inputs (e.g. missing API key).
            # Fall back per existing project design: missing/unconfigured key
            # allows fallback to the secondary provider.
            continue

        except Exception:
            # Runtime errors from the provider.
            continue

    if stream:
        return iter([ERROR_RESPONSE])

    return ERROR_RESPONSE


def _stream_with_fallback(
    current_generator,
    current_provider,
    system_prompt,
    messages,
    image=None,
):
    """Stream provider output with safe fallback handling.

    Rules:
    1. Failure before emitting content -> try the next provider.
    2. Failure after emitting content -> stop immediately.
    3. Never forward ERROR_RESPONSE as normal content.
    4. If all providers fail before content -> yield ERROR_RESPONSE.
    5. Preserve normal streaming behavior.
    """

    def _stream_fallback_candidates():
        """Try remaining providers until one completes successfully."""

        for candidate in _FALLBACK_ORDER:
            if candidate == current_provider or candidate not in _PROVIDERS:
                continue

            emitted_by_candidate = False

            try:
                fallback_result = _PROVIDERS[candidate](
                    system_prompt,
                    messages,
                    image=image,
                    stream=True,
                )

                if isinstance(fallback_result, str):
                    if fallback_result == ERROR_RESPONSE:
                        continue

                    yield fallback_result
                    return

                for fallback_chunk in fallback_result:

                    if fallback_chunk == ERROR_RESPONSE:
                        if emitted_by_candidate:
                            # Partial response already delivered.
                            # Do not forward the error or try another provider.
                            return

                        # This provider failed before producing content.
                        # Try the next provider.
                        break

                    emitted_by_candidate = True
                    yield fallback_chunk

                else:
                    # Provider completed successfully.
                    return

            except StreamInterruptedError:
                # Interruption after partial content must reach the UI so the
                # partial answer is not saved or treated as complete.
                raise

            except Exception:
                if emitted_by_candidate:
                    # Never append another provider's response
                    # after partial content has been delivered.
                    return

                # Failed before content. Try the next provider.
                continue

        # Every fallback provider failed before producing content.
        yield ERROR_RESPONSE

    emitted_any = False

    try:
        for chunk in current_generator:

            if chunk == ERROR_RESPONSE:
                if emitted_any:
                    # Primary failed after producing content.
                    # Stop without forwarding the error marker.
                    return

                # Primary failed before producing content.
                yield from _stream_fallback_candidates()
                return

            emitted_any = True
            yield chunk

    except StreamInterruptedError:
        # Propagate interruption so the UI can label partial content and skip
        # saving/post-processing it as a completed response.
        raise

    except Exception:
        if emitted_any:
            # Primary failed after partial output.
            # Do not append a secondary provider's response.
            return

        # Primary failed before producing content.
        yield from _stream_fallback_candidates()


def get_available_providers():
    """Return the list of provider names that have valid configuration."""

    available = []

    for name in _PROVIDERS:
        try:
            if name == "gemini":
                from llm.gemini_llm import _get_api_key as key_fn
            else:
                from llm.openai_llm import _get_api_key as key_fn

            key_fn()
            available.append(name)

        except Exception:
            pass

    return available
