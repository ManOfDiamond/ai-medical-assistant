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


TRUNCATED_REPORT_NOTE = (
    "Note: the report below was truncated because it was too long. "
    "Only its first part is included. If the answer may be in the missing part, "
    "say that it is not in the analyzed portion instead of guessing."
)


def build_pdf_chat_prompt(report_context: str = "", was_truncated: bool = False) -> str:
    """Build the PDF follow-up Q&A prompt, optionally including report context."""
    base = PDF_CHAT_PROMPT.strip()
    if report_context and report_context.strip():
        note = f"\n\n{TRUNCATED_REPORT_NOTE}" if was_truncated else ""
        return f"{base}{note}\n\nReport Context:\n{report_context.strip()}"
    return base