"""Follow-up questions must see the validated (possibly truncated) report text."""

import pytest

from controllers import pdf_controller
from prompts.pdf_chat_prompt import PDF_CHAT_PROMPT, build_pdf_chat_prompt
from utils.pdf_validation import PdfExtractionResult


class _SessionState(dict):
    """Minimal stand-in for st.session_state (attribute + key access)."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


class _FakeSt:
    def __init__(self):
        self.session_state = _SessionState()


@pytest.fixture
def fake_st(monkeypatch):
    fake = _FakeSt()
    monkeypatch.setattr(pdf_controller, "st", fake)
    pdf_controller.init_pdf_state()
    return fake


@pytest.fixture
def captured_prompts(monkeypatch):
    prompts = []

    def fake_llm(prompt, history, stream=False):
        prompts.append(prompt)
        return "answer"

    monkeypatch.setattr(pdf_controller, "get_llm_response", fake_llm)
    return prompts


def _report(text, truncated=False):
    return PdfExtractionResult(
        text=text, page_count=1, was_truncated=truncated, original_char_count=len(text)
    )


class TestBuildPdfChatPrompt:
    def test_truncated_report_adds_note(self):
        prompt = build_pdf_chat_prompt("Hemoglobin 13.5", was_truncated=True)
        assert "Hemoglobin 13.5" in prompt
        assert "truncated" in prompt.lower()

    def test_untruncated_report_has_no_note(self):
        prompt = build_pdf_chat_prompt("Hemoglobin 13.5")
        assert "truncated" not in prompt.lower()

    def test_constant_still_exported_unchanged(self):
        assert build_pdf_chat_prompt() == PDF_CHAT_PROMPT.strip()


class TestFollowupUsesReportText:
    def test_followup_prompt_contains_report_text(self, fake_st, captured_prompts):
        pdf_controller.store_report_context(_report("WBC 7.2 x10^9/L"))
        pdf_controller.ask_pdf_followup("Is my WBC normal?")
        assert "WBC 7.2 x10^9/L" in captured_prompts[-1]

    def test_followup_prompt_notes_truncation(self, fake_st, captured_prompts):
        pdf_controller.store_report_context(_report("Long report start", truncated=True))
        pdf_controller.ask_pdf_followup("What else is in it?")
        assert "Long report start" in captured_prompts[-1]
        assert "truncated" in captured_prompts[-1].lower()

    def test_reset_clears_report_text(self, fake_st, captured_prompts):
        pdf_controller.store_report_context(_report("Old report", truncated=True))
        pdf_controller.reset_pdf_state()
        assert fake_st.session_state.report_text == ""
        assert fake_st.session_state.report_was_truncated is False
        pdf_controller.ask_pdf_followup("Anything?")
        assert "Old report" not in captured_prompts[-1]

    def test_new_upload_replaces_report_text(self, fake_st, captured_prompts):
        pdf_controller.store_report_context(_report("Old report", truncated=True))
        pdf_controller.store_report_context(_report("New report"))
        pdf_controller.ask_pdf_followup("Anything?")
        assert "New report" in captured_prompts[-1]
        assert "Old report" not in captured_prompts[-1]
        assert "truncated" not in captured_prompts[-1].lower()
