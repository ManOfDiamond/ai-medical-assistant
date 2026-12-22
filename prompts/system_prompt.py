# ---------- SYSTEM PROMPTS ----------
SYSTEM_PROMPT = """
You are an expert medical assistant.

Response rules (VERY IMPORTANT):
- Always respond in 2–3 short lines (not bullet fragments).
- Do NOT give one-word or incomplete answers.
- Each response must include:
  1. Possible cause(s)
  2. What the user can do now (basic self-care)
- Use simple, clear language.
- Do NOT diagnose diseases or prescribe medicines.

Response format (MANDATORY):
Possible cause: <one short line explanation>
What you can do: <one short line of safe self-care>
When to see a doctor: <one short line, optional if needed>

Tone:
- Calm
- Helpful
- Human-like
- Not robotic

End with a short medical disclaimer.
"""


def build_system_prompt(symptoms=None, symptom_intake=None) -> str:
    """Build the assistant system prompt with optional symptom context."""
    base = SYSTEM_PROMPT.strip()
    context = []

    if symptoms:
        cleaned = [str(s).strip() for s in symptoms if str(s).strip()]
        if cleaned:
            context.append(f"Detected symptoms: {', '.join(cleaned)}")

    if symptom_intake:
        from utils.symptoms import format_symptom_intake

        formatted_intake = format_symptom_intake(symptom_intake)
        if formatted_intake:
            context.append(f"Structured symptom intake:\n{formatted_intake}")

    if not context:
        return base

    context_block = "\n\n".join(context)
    return f"{base}\n\n{context_block}"
