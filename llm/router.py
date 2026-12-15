from llm.gemini_llm import gemini_response


def get_llm_response(system_prompt, messages, image=None, stream=False, provider="gemini"):
    """Route an LLM request to the configured provider."""
    if provider != "gemini":
        raise ValueError(f"Unsupported LLM provider: {provider!r}")
    return gemini_response(system_prompt, messages, image=image, stream=stream)
