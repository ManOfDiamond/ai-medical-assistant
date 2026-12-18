"""ai-medical-assistant LLM provider package.

Exports a common generation interface and provider-specific implementations.
"""

from llm.openai_llm import openai_response  # noqa: F401
from llm.gemini_llm import gemini_response  # noqa: F401

# Core interface: generate(system_prompt, messages, image=None, stream=False)
# Both providers implement this signature.
