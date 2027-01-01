"""Unit tests for prompt constants and builders in prompts/."""

from prompts.pdf_chat_prompt import PDF_CHAT_PROMPT, build_pdf_chat_prompt
from prompts.pdf_prompt import PDF_PROMPT, build_pdf_prompt
from prompts.system_prompt import SYSTEM_PROMPT, build_system_prompt


class TestPromptTemplates:
    def test_prompt_constants_include_safety_rules(self):
        for prompt in (SYSTEM_PROMPT, PDF_PROMPT, PDF_CHAT_PROMPT):
            assert isinstance(prompt, str)
            assert prompt.strip()
            assert "disclaimer" in prompt.lower()
            assert "do not diagnose diseases or prescribe medicines" in prompt.lower()

    def test_build_system_prompt_without_and_with_symptoms(self):
        assert build_system_prompt() == SYSTEM_PROMPT.strip()
        assert build_system_prompt(["", "  "]) == SYSTEM_PROMPT.strip()

        with_symptoms = build_system_prompt(["fever", "cough"])
        assert with_symptoms.startswith(SYSTEM_PROMPT.strip())
        assert "Detected symptoms: fever, cough" in with_symptoms

    def test_build_system_prompt_includes_formatted_symptom_intake(self):
        prompt = build_system_prompt(symptom_intake={
            "primary_symptom": "Headache",
            "duration": "2 days",
            "severity": 7,
        })

        assert "Structured symptom intake:" in prompt
        assert "Primary symptom: Headache" in prompt
        assert "Duration: 2 days" in prompt
        assert "Severity (1-10): 7" in prompt

    def test_build_system_prompt_handles_empty_symptom_intake(self):
        assert build_system_prompt(symptom_intake={}) == SYSTEM_PROMPT.strip()

    def test_pdf_prompt_has_single_report_structure(self):
        sections = (
            "1. **Key Findings**",
            "2. **Normal Results Review**",
            "3. **Questions for Your Doctor / Next Steps**",
        )
        positions = [PDF_PROMPT.index(section) for section in sections]
        assert positions == sorted(positions)

        # The chat format from SYSTEM_PROMPT must not leak into report analysis.
        for label in ("possible cause", "what you can do", "when to see a doctor"):
            assert label not in PDF_PROMPT.lower()

    def test_build_pdf_prompt(self):
        assert build_pdf_prompt() == PDF_PROMPT.strip()

        with_report = build_pdf_prompt("  Hemoglobin: 13.5 g/dL  ")
        assert with_report.startswith(PDF_PROMPT.strip())
        assert "Medical Report:\nHemoglobin: 13.5 g/dL" in with_report

    def test_build_pdf_chat_prompt(self):
        assert build_pdf_chat_prompt() == PDF_CHAT_PROMPT.strip()

        with_context = build_pdf_chat_prompt("WBC count is normal.")
        assert with_context.startswith(PDF_CHAT_PROMPT.strip())
        assert "Report Context:\nWBC count is normal." in with_context
