"""Follow-up questions must see the validated (possibly truncated) report text."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from controllers import pdf_controller
from llm.gemini_llm import AUTH_ERROR_RESPONSE, ERROR_RESPONSE, StreamInterruptedError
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


EXPLANATION = {"role": "assistant", "content": "Explanation"}


def _interrupted_stream():
    yield "Partial answer"
    raise StreamInterruptedError("Partial answer")


STREAM_FAILURES = pytest.mark.parametrize("make_response, banner, partial", [
    (lambda: iter([ERROR_RESPONSE]), "trouble reaching the model", False),
    (lambda: iter([AUTH_ERROR_RESPONSE]), "API key is missing or invalid", False),
    (_interrupted_stream, "interrupted partway through", True),
])


class TestPdfViewReruns:
    @pytest.fixture
    def reruns(self, monkeypatch):
        calls = []
        rerun = st.rerun

        def counting_rerun(*args, **kwargs):
            calls.append(args)
            rerun(*args, **kwargs)

        monkeypatch.setattr(st, "rerun", counting_rerun)
        return calls

    @pytest.fixture
    def pdf_app(self, tmp_path, monkeypatch, reruns):
        """The report page with a report uploaded but not explained yet."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("GEMINI_API_KEY", "offline-test")
        monkeypatch.setattr("views.pdf_view.extract_pdf_text", lambda file: _report("WBC 7.2"))
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10).run()
        next(b for b in app.button if b.label == "Continue as Guest").click().run()
        app.sidebar.radio[0].set_value("Medical Report Explainer").run()
        app.file_uploader[0].set_value(("report.pdf", b"offline", "application/pdf")).run()
        return app

    @staticmethod
    def _respond(monkeypatch, make_response):
        monkeypatch.setattr(pdf_controller, "get_llm_response", lambda *args, **kwargs: make_response())

    def _explain(self, app, monkeypatch, make_response=lambda: iter(["Explanation"])):
        self._respond(monkeypatch, make_response)
        next(b for b in app.button if b.label == "Explain Report").click().run()

    @staticmethod
    def _assert_error_shown_once(app, reruns, banner, partial):
        assert not app.exception
        assert len(reruns) == 1
        assert sum(banner in e.value for e in app.error) == 1
        assert [m.value for m in app.markdown].count("Partial answer") == partial

        app.run()
        assert len(reruns) == 1
        assert not app.error
        assert "Partial answer" not in [m.value for m in app.markdown]

    def test_viewing_explained_report_does_not_rerun(self, pdf_app, monkeypatch, reruns):
        self._explain(pdf_app, monkeypatch)
        assert len(reruns) == 1
        assert pdf_app.session_state["report_messages"] == [EXPLANATION]

        pdf_app.run()
        assert not pdf_app.exception
        assert len(reruns) == 1

    def test_completed_followup_is_saved_with_one_rerun(self, pdf_app, monkeypatch, reruns):
        self._explain(pdf_app, monkeypatch)
        reruns.clear()
        self._respond(monkeypatch, lambda: iter(["Yes"]))
        pdf_app.chat_input[0].set_value("Is my WBC normal?").run()

        assert len(reruns) == 1
        assert pdf_app.session_state["report_messages"] == [
            EXPLANATION,
            {"role": "user", "content": "Is my WBC normal?"},
            {"role": "assistant", "content": "Yes"},
        ]

    @STREAM_FAILURES
    def test_explain_error_stays_visible(self, pdf_app, monkeypatch, reruns, make_response, banner, partial):
        self._explain(pdf_app, monkeypatch, make_response)

        assert pdf_app.session_state["report_messages"] == []
        assert any(b.label == "Explain Report" for b in pdf_app.button)
        self._assert_error_shown_once(pdf_app, reruns, banner, partial)

    @STREAM_FAILURES
    def test_followup_error_stays_visible(self, pdf_app, monkeypatch, reruns, make_response, banner, partial):
        self._explain(pdf_app, monkeypatch)
        reruns.clear()
        self._respond(monkeypatch, make_response)
        pdf_app.chat_input[0].set_value("Is my WBC normal?").run()

        # The question stays in the history and on screen; the failed answer is not saved.
        question = {"role": "user", "content": "Is my WBC normal?"}
        assert pdf_app.session_state["report_messages"] == [EXPLANATION, question]
        assert [m.value for m in pdf_app.markdown].count("Is my WBC normal?") == 1
        self._assert_error_shown_once(pdf_app, reruns, banner, partial)
