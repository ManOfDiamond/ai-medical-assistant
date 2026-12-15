"""Mocked tests for llm/router.py and llm/gemini_llm.py (no live API calls)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from llm import gemini_llm, router


@pytest.fixture
def mock_gemini(monkeypatch):
    """Patch st.secrets, genai.configure, and genai.GenerativeModel."""
    configured_keys = []
    mock_model = MagicMock()

    monkeypatch.setattr(gemini_llm.st, "secrets", {"GEMINI_API_KEY": "fake-secret-key"})
    monkeypatch.setattr(
        gemini_llm.genai,
        "configure",
        lambda api_key: configured_keys.append(api_key),
    )
    monkeypatch.setattr(
        gemini_llm.genai,
        "GenerativeModel",
        lambda model_name: mock_model,
    )
    return SimpleNamespace(model=mock_model, configured_keys=configured_keys)


class TestGeminiAndRouterSuccess:
    def test_router_and_gemini_success_with_image(self, mock_gemini):
        mock_gemini.model.generate_content.return_value = SimpleNamespace(text="  Stay hydrated.  ")

        messages = [
            {"role": "user", "content": "I have a fever."},
            {"role": "assistant", "content": "Rest and monitor temperature."},
            {"role": "system", "content": "ignored in parts"},
        ]
        fake_image = object()

        reply = router.get_llm_response("SYSTEM", messages, image=fake_image)

        assert reply == "Stay hydrated."
        assert mock_gemini.configured_keys == ["fake-secret-key"]
        called_parts = mock_gemini.model.generate_content.call_args.args[0]
        assert called_parts == ["SYSTEM", "I have a fever.", "Rest and monitor temperature.", fake_image]

    def test_empty_response_returns_fallback_message(self, mock_gemini):
        mock_gemini.model.generate_content.return_value = SimpleNamespace(text="")

        reply = gemini_llm.gemini_response("SYSTEM", [{"role": "user", "content": "hi"}])
        assert reply == gemini_llm.EMPTY_RESPONSE

    def test_env_fallback_when_secrets_missing(self, monkeypatch):
        mock_model = MagicMock()
        mock_model.generate_content.return_value = SimpleNamespace(text="OK")
        configured_keys = []

        monkeypatch.setattr(gemini_llm.st, "secrets", {})
        monkeypatch.setenv("GEMINI_API_KEY", "env-fallback-key")
        monkeypatch.setattr(gemini_llm.genai, "configure", lambda api_key: configured_keys.append(api_key))
        monkeypatch.setattr(gemini_llm.genai, "GenerativeModel", lambda _: mock_model)

        reply = gemini_llm.gemini_response("SYSTEM", [{"role": "user", "content": "hi"}])
        assert reply == "OK"
        assert configured_keys == ["env-fallback-key"]


class TestStreaming:
    def test_streaming_yields_non_empty_chunks(self, mock_gemini):
        mock_gemini.model.generate_content.return_value = iter([
            SimpleNamespace(text="Possible cause: "),
            SimpleNamespace(text=""),
            SimpleNamespace(text=None),
            SimpleNamespace(text="viral infection."),
        ])

        chunks = list(
            router.get_llm_response(
                "SYSTEM",
                [{"role": "user", "content": "fever"}],
                stream=True,
            )
        )

        assert chunks == ["Possible cause: ", "viral infection."]
        assert mock_gemini.model.generate_content.call_args.kwargs == {"stream": True}

    def test_streaming_empty_yields_fallback(self, mock_gemini):
        mock_gemini.model.generate_content.return_value = iter([SimpleNamespace(text="")])

        chunks = list(
            gemini_llm.gemini_response("SYSTEM", [{"role": "user", "content": "hi"}], stream=True)
        )
        assert chunks == [gemini_llm.EMPTY_RESPONSE]

    def test_streaming_api_error_yields_error_message(self, mock_gemini):
        mock_gemini.model.generate_content.side_effect = RuntimeError("stream interrupted")

        chunks = list(
            gemini_llm.gemini_response("SYSTEM", [{"role": "user", "content": "hi"}], stream=True)
        )
        assert chunks == [gemini_llm.ERROR_RESPONSE]


class TestMalformedInputAndErrors:
    @pytest.mark.parametrize(
        "system_prompt,messages",
        [
            ("", [{"role": "user", "content": "hi"}]),
            (None, [{"role": "user", "content": "hi"}]),
            ("SYSTEM", None),
            ("SYSTEM", "not-a-list"),
            ("SYSTEM", ["not-a-dict"]),
            ("SYSTEM", [{"role": "invalid", "content": "hi"}]),
            ("SYSTEM", [{"role": "user", "content": 123}]),
            ("SYSTEM", [{"role": "user"}]),
        ],
    )
    def test_malformed_inputs_raise_value_error(self, system_prompt, messages):
        with pytest.raises(ValueError):
            gemini_llm.gemini_response(system_prompt, messages)

    def test_malformed_input_with_stream_raises_eagerly(self):
        with pytest.raises(ValueError):
            gemini_llm.gemini_response("SYSTEM", "bad-messages", stream=True)

    def test_router_rejects_unknown_provider(self):
        with pytest.raises(ValueError, match="Unsupported LLM provider"):
            router.get_llm_response("SYSTEM", [{"role": "user", "content": "hi"}], provider="openai")

    def test_api_exception_returns_error_string(self, mock_gemini):
        mock_gemini.model.generate_content.side_effect = RuntimeError("429 quota exceeded")

        reply = router.get_llm_response("SYSTEM", [{"role": "user", "content": "hi"}])
        assert reply == gemini_llm.ERROR_RESPONSE

    def test_missing_api_key_returns_error_string(self, monkeypatch):
        monkeypatch.setattr(gemini_llm.st, "secrets", {})
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        reply = gemini_llm.gemini_response("SYSTEM", [{"role": "user", "content": "hi"}])
        assert reply == gemini_llm.ERROR_RESPONSE
