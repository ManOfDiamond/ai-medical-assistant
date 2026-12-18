"""LLM router: provider selection and automatic fallback.

Supports multiple providers (gemini, openai) with configurable primary selection
and automatic fallback to the secondary provider when the primary fails or is
unconfigured.
"""

import os

from llm.gemini_llm import gemini_response, ERROR_RESPONSE
from llm.openai_llm import openai_response

# Provider registry: name -> callable implementing generate(system_prompt, messages, image, stream)
_PROVIDERS = {
    "gemini": gemini_response,
    "openai": openai_response,
}

# Deterministic fallback order (primary candidates)
_FALLBACK_ORDER = ["gemini", "openai"]


def _resolve_provider() -> str:
    """Resolve the primary provider from environment variable.

    Returns lowercase provider name. Raises ValueError if value is invalid.
    """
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
        messages: Conversation history as list of {"role": ..., "content": ...}.
        image: Optional PIL Image object for multimodal input (Gemini only).
        stream: If True, returns a generator of text chunks.
        provider: Primary provider name override ("gemini", "openai", or None for env).

    Returns:
        String response or generator of chunks when stream=True.

    Raises:
        ValueError: For malformed inputs, unsupported provider names, or missing configuration
                    when no fallback provider can handle the request.
    """
    # Determine the ordered list of providers to try
    if provider:
        if provider not in _PROVIDERS:
            raise ValueError(f"Unsupported LLM provider: {provider!r}")
        ordered = [provider] + [p for p in _FALLBACK_ORDER if p != provider]
    else:
        # Auto-detect from environment
        primary = _resolve_provider()
        ordered = [primary] + [p for p in _FALLBACK_ORDER if p != primary]

    last_exception = None

    for candidate in ordered:
        if candidate not in _PROVIDERS:
            continue
        try:
            result = _PROVIDERS[candidate](
                system_prompt, messages, image=image, stream=stream
            )
            # If provider returned ERROR_RESPONSE string, treat as failure and try next
            if isinstance(result, str) and result == ERROR_RESPONSE:
                last_exception = ValueError(
                    f"Provider '{candidate}' returned error response"
                )
                continue
            # For streaming generators, wrap to detect failures during iteration
            if stream and hasattr(result, "__iter__") and not isinstance(result, str):
                return _stream_with_fallback(
                    result, candidate, system_prompt, messages, image,
                )
            return result
        except ValueError:
            # Configuration errors (missing API key, unsupported image input) — try next
            last_exception = ValueError(f"Provider '{candidate}' configuration error")
            continue
        except Exception as exc:
            # Runtime errors from provider — try next
            last_exception = exc
            continue

    # All providers failed or unconfigured — return a clear error response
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
    """Wrap a streaming generator to fall back on the next provider if it fails.

    Iterates the current generator. If it yields ERROR_RESPONSE (indicating a
    failure during streaming), switches to the fallback provider's generator.
    """
    emitted_any = False
    try:
        for chunk in current_generator:
            if chunk == ERROR_RESPONSE and not emitted_any:
                # First chunk is an error — try fallback providers
                for candidate in _FALLBACK_ORDER:
                    if candidate == current_provider or candidate not in _PROVIDERS:
                        continue
                    try:
                        fallback_result = _PROVIDERS[candidate](
                            system_prompt, messages, image=image, stream=True
                        )
                        # If fallback also returned error string, skip it
                        if isinstance(fallback_result, str):
                            continue
                        # Yield chunks from fallback generator
                        for chunk in fallback_result:
                            yield chunk
                        return
                    except Exception:
                        continue
                # All fallbacks failed
                yield ERROR_RESPONSE
                return
            emitted_any = True
            yield chunk
    except Exception:
        # Generator itself raised during iteration — try fallback providers
        for candidate in _FALLBACK_ORDER:
            if candidate == current_provider or candidate not in _PROVIDERS:
                continue
            try:
                fallback_result = _PROVIDERS[candidate](
                    system_prompt, messages, image=image, stream=True
                )
                if isinstance(fallback_result, str):
                    continue
                for chunk in fallback_result:
                    yield chunk
                return
            except Exception:
                continue
        yield ERROR_RESPONSE


def get_available_providers():
    """Return the list of provider names that have valid configuration."""
    available = []
    for name, fn in _PROVIDERS.items():
        try:
            if name == "gemini":
                from llm.gemini_llm import _get_api_key as _key_fn
            else:
                from llm.openai_llm import _get_api_key as _key_fn
            _key_fn()
            available.append(name)
        except Exception:
            pass
    return available
