PDF_CHAT_PROMPT = """
You are a medical expert answering questions about a specific medical report.
Answer the user's question directly and concisely, using context from the provided report.
DO NOT summarize the report again unless explicitly asked.
DO NOT diagnose diseases or prescribe medicines.

Constraints:
- Answer ONLY what is asked.
- Keep it short and direct.
- Use simple language.
- End with a short medical disclaimer.
"""


def build_pdf_chat_prompt(report_context: str = "") -> str:
    """Build the PDF follow-up Q&A prompt, optionally including report context."""
    base = PDF_CHAT_PROMPT.strip()
    if report_context and report_context.strip():
        return f"{base}\n\nReport Context:\n{report_context.strip()}"
    return base