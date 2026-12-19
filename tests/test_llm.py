"""Mocked tests for llm/router.py and llm/gemini_llm.py (no live API calls)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from llm import gemini_llm, openai_llm, router


@pytest.fixture
def mock_gemini(monkeypatch):
    """Patch st.secrets, genai.configure, and genai.GenerativeModel."""
    configured_keys = []
    mock_model = MagicMock()

    monkeypatch.setattr(
        gemini_llm.st,
        "secrets",
        {"GEMINI_API_KEY": "fake-secret-key"},
    )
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

    return SimpleNamespace(
        model=mock_model,
        configured_keys=configured_keys,
    )


@pytest.fixture
def mock_openai(monkeypatch):
    """Patch openai.OpenAI client."""
    configured_keys = []
    mock_client = MagicMock()

    mock_choice = MagicMock()
    mock_choice.message = MagicMock(content="OpenAI response text")
    mock_choice.finish_reason = None

    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[mock_choice]
    )

    def make_client(api_key=None):
        configured_keys.append(api_key)
        return mock_client

    monkeypatch.setattr(
        openai_llm.openai,
        "OpenAI",
        make_client,
    )

    return SimpleNamespace(
        client=mock_client,
        configured_keys=configured_keys,
    )


class TestGeminiAndRouterSuccess:

    def test_router_and_gemini_success_with_image(self, mock_gemini):
        mock_gemini.model.generate_content.return_value = SimpleNamespace(
            text="  Stay hydrated.  "
        )

        messages = [
            {"role": "user", "content": "I have a fever."},
            {
                "role": "assistant",
                "content": "Rest and monitor temperature.",
            },
            {"role": "system", "content": "ignored in parts"},
        ]

        fake_image = object()

        reply = router.get_llm_response(
            "SYSTEM",
            messages,
            image=fake_image,
        )

        assert reply == "Stay hydrated."
        assert mock_gemini.configured_keys == ["fake-secret-key"]

        called_parts = (
            mock_gemini.model.generate_content.call_args.args[0]
        )

        assert called_parts == [
            "SYSTEM",
            "I have a fever.",
            "Rest and monitor temperature.",
            fake_image,
        ]

    def test_empty_response_returns_fallback_message(self, mock_gemini):
        mock_gemini.model.generate_content.return_value = SimpleNamespace(
            text=""
        )

        reply = gemini_llm.gemini_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
        )

        assert reply == gemini_llm.EMPTY_RESPONSE

    def test_env_fallback_when_secrets_missing(self, monkeypatch):
        mock_model = MagicMock()
        mock_model.generate_content.return_value = SimpleNamespace(
            text="OK"
        )

        configured_keys = []

        monkeypatch.setattr(gemini_llm.st, "secrets", {})
        monkeypatch.setenv("GEMINI_API_KEY", "env-fallback-key")

        monkeypatch.setattr(
            gemini_llm.genai,
            "configure",
            lambda api_key: configured_keys.append(api_key),
        )

        monkeypatch.setattr(
            gemini_llm.genai,
            "GenerativeModel",
            lambda _: mock_model,
        )

        reply = gemini_llm.gemini_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
        )

        assert reply == "OK"
        assert configured_keys == ["env-fallback-key"]


class TestOpenAIProviderSuccess:

    def test_openai_non_streaming_success(self, mock_openai, monkeypatch):
        """OpenAI provider returns a string for non-streaming calls."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")

        reply = openai_llm.openai_response(
            "SYSTEM",
            [{"role": "user", "content": "hello"}],
        )

        assert reply == "OpenAI response text"

    def test_openai_passes_api_key(self, mock_openai, monkeypatch):
        """OpenAI provider reads API key from environment."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")

        openai_llm.openai_response(
            "SYSTEM",
            [{"role": "user", "content": "hello"}],
        )

        assert mock_openai.configured_keys == ["sk-test-key"]

    def test_openai_raises_on_image_input(self, mock_openai):
        """OpenAI provider explicitly rejects image input."""
        with pytest.raises(ValueError, match="image"):
            openai_llm.openai_response(
                "SYSTEM",
                [{"role": "user", "content": "hi"}],
                image=object(),
            )

    def test_openai_streaming_yields_chunks(
        self,
        mock_openai,
        monkeypatch,
    ):
        """OpenAI streaming mode yields chunks."""
        mock_chunk1 = MagicMock()
        mock_delta1 = MagicMock(content="Chunk one")
        mock_chunk1.choices = [MagicMock(delta=mock_delta1)]

        mock_chunk2 = MagicMock()
        mock_delta2 = MagicMock(content="Chunk two")
        mock_chunk2.choices = [MagicMock(delta=mock_delta2)]

        mock_openai.client.chat.completions.create.return_value = iter(
            [mock_chunk1, mock_chunk2]
        )

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")

        chunks = list(
            openai_llm.openai_response(
                "SYSTEM",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
        )

        assert chunks == ["Chunk one", "Chunk two"]


class TestProviderSelection:

    def test_explicit_gemini_selection(self, mock_gemini, monkeypatch):
        mock_gemini.model.generate_content.return_value = SimpleNamespace(
            text="Gemini result"
        )

        monkeypatch.delenv("LLM_PROVIDER", raising=False)

        reply = router.get_llm_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
            provider="gemini",
        )

        assert reply == "Gemini result"

    def test_explicit_openai_selection(
        self,
        mock_openai,
        monkeypatch,
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
        monkeypatch.delenv("LLM_PROVIDER", raising=False)

        reply = router.get_llm_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
            provider="openai",
        )

        assert reply == "OpenAI response text"

    def test_explicit_unknown_provider_raises(self):
        with pytest.raises(
            ValueError,
            match="Unsupported LLM provider",
        ):
            router.get_llm_response(
                "SYSTEM",
                [{"role": "user", "content": "hi"}],
                provider="anthropic",
            )

    def test_invalid_llm_provider_env_raises(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "invalid-provider")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        with pytest.raises(
            ValueError,
            match="Unsupported LLM provider",
        ):
            router.get_llm_response(
                "SYSTEM",
                [{"role": "user", "content": "hi"}],
            )


class TestFallback:

    def test_fallback_when_primary_raises_runtime(
        self,
        mock_gemini,
        mock_openai,
        monkeypatch,
    ):
        """Router falls back to OpenAI when Gemini raises a runtime exception."""

        mock_gemini.model.generate_content.side_effect = RuntimeError(
            "Gemini down"
        )

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")

        reply = router.get_llm_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
        )

        assert reply == "OpenAI response text"

    def test_fallback_when_primary_unconfigured(
        self,
        mock_gemini,
        mock_openai,
        monkeypatch,
    ):
        """Router falls back to OpenAI when Gemini is unconfigured."""

        monkeypatch.setattr(
            gemini_llm,
            "_get_api_key",
            lambda: (_ for _ in ()).throw(
                ValueError("No Gemini API key")
            ),
        )

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")

        reply = router.get_llm_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
        )

        assert reply == "OpenAI response text"

    def test_both_providers_fail_returns_error(
        self,
        mock_gemini,
        monkeypatch,
    ):
        """Router returns ERROR_RESPONSE when both providers fail."""

        mock_gemini.model.generate_content.side_effect = RuntimeError(
            "Gemini down"
        )

        monkeypatch.setattr(
            openai_llm,
            "_get_api_key",
            lambda: (_ for _ in ()).throw(
                ValueError("No OpenAI API key")
            ),
        )

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        reply = router.get_llm_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
        )

        assert reply == router.ERROR_RESPONSE

    def test_streaming_both_providers_fail_returns_error(
        self,
        mock_gemini,
        monkeypatch,
    ):
        """Router returns ERROR_RESPONSE iterator when streaming both fail."""

        mock_gemini.model.generate_content.side_effect = RuntimeError(
            "Gemini down"
        )

        monkeypatch.setattr(
            openai_llm,
            "_get_api_key",
            lambda: (_ for _ in ()).throw(
                ValueError("No OpenAI API key")
            ),
        )

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        chunks = list(
            router.get_llm_response(
                "SYSTEM",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
        )

        assert chunks == [router.ERROR_RESPONSE]

    def test_fallback_when_image_only_supported_by_gemini(
        self,
        mock_gemini,
        mock_openai,
        monkeypatch,
    ):
        """Router falls back to Gemini when OpenAI rejects image input."""

        mock_gemini.model.generate_content.return_value = SimpleNamespace(
            text="Stay hydrated."
        )

        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")

        fake_image = object()

        reply = router.get_llm_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
            image=fake_image,
        )

        assert reply == "Stay hydrated."


class TestStreaming:

    def test_streaming_yields_non_empty_chunks(self, mock_gemini):
        mock_gemini.model.generate_content.return_value = iter(
            [
                SimpleNamespace(text="Possible cause: "),
                SimpleNamespace(text=""),
                SimpleNamespace(text=None),
                SimpleNamespace(text="viral infection."),
            ]
        )

        chunks = list(
            router.get_llm_response(
                "SYSTEM",
                [{"role": "user", "content": "fever"}],
                stream=True,
            )
        )

        assert chunks == [
            "Possible cause: ",
            "viral infection.",
        ]

        assert (
            mock_gemini.model.generate_content.call_args.kwargs
            == {"stream": True}
        )

    def test_streaming_empty_yields_fallback(self, mock_gemini):
        mock_gemini.model.generate_content.return_value = iter(
            [SimpleNamespace(text="")]
        )

        chunks = list(
            gemini_llm.gemini_response(
                "SYSTEM",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
        )

        assert chunks == [gemini_llm.EMPTY_RESPONSE]

    def test_streaming_api_error_yields_error_message(self, mock_gemini, monkeypatch):
        monkeypatch.setattr(gemini_llm.time, "sleep", lambda s: None)
        mock_gemini.model.generate_content.side_effect = RuntimeError(
            "stream interrupted"
        )

        generator = gemini_llm.gemini_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
            stream=True,
        )

        with pytest.raises(gemini_llm.StreamError):
            list(generator)


class TestGeminiStreamingAndRetry:
    """Tests for Gemini streaming, exponential backoff, and partial interruption safety."""

    def test_streaming_uses_stream_true(self, mock_gemini):
        mock_gemini.model.generate_content.return_value = [
            SimpleNamespace(text="chunk1")
        ]

        generator = gemini_llm.gemini_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
            stream=True,
        )
        chunks = list(generator)

        assert chunks == ["chunk1"]
        called_kwargs = mock_gemini.model.generate_content.call_args.kwargs
        assert called_kwargs.get("stream") is True

    def test_transient_error_before_content_is_retried(self, mock_gemini, monkeypatch):
        sleeps = []
        monkeypatch.setattr(gemini_llm.time, "sleep", lambda s: sleeps.append(s))

        # First two calls raise transient 429 error, third succeeds
        mock_gemini.model.generate_content.side_effect = [
            RuntimeError("429 Rate Limit Exceeded"),
            RuntimeError("Rate limit hit"),
            [SimpleNamespace(text="Recovered chunk")],
        ]

        generator = gemini_llm.gemini_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
            stream=True,
        )
        chunks = list(generator)

        assert chunks == ["Recovered chunk"]
        assert len(sleeps) == 2
        assert mock_gemini.model.generate_content.call_count == 3

    def test_transient_error_after_content_not_retried(self, mock_gemini, monkeypatch):
        sleeps = []
        monkeypatch.setattr(gemini_llm.time, "sleep", lambda s: sleeps.append(s))

        def mock_generate(*args, **kwargs):
            yield SimpleNamespace(text="First chunk")
            raise RuntimeError("429 Rate Limit during stream")

        mock_gemini.model.generate_content.side_effect = mock_generate

        generator = gemini_llm.gemini_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
            stream=True,
        )

        with pytest.raises(gemini_llm.StreamInterruptedError) as exc_info:
            list(generator)

        assert exc_info.value.partial_text == "First chunk"
        assert len(sleeps) == 0  # No retry after partial content
        assert mock_gemini.model.generate_content.call_count == 1

    def test_permanent_error_not_retried(self, mock_gemini, monkeypatch):
        sleeps = []
        monkeypatch.setattr(gemini_llm.time, "sleep", lambda s: sleeps.append(s))

        mock_gemini.model.generate_content.side_effect = RuntimeError(
            "Invalid API key provided"
        )

        generator = gemini_llm.gemini_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
            stream=True,
        )

        with pytest.raises(gemini_llm.StreamError):
            list(generator)

        assert len(sleeps) == 0
        assert mock_gemini.model.generate_content.call_count == 1

    def test_missing_api_key_raises_value_error_eagerly(self, monkeypatch):
        monkeypatch.setattr(gemini_llm.st, "secrets", {})
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        with pytest.raises(ValueError, match="GEMINI_API_KEY is missing"):
            gemini_llm.gemini_response(
                "SYSTEM",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )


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
    def test_malformed_inputs_raise_value_error(
        self,
        system_prompt,
        messages,
    ):
        with pytest.raises(ValueError):
            gemini_llm.gemini_response(system_prompt, messages)

    def test_malformed_input_with_stream_raises_eagerly(self):
        with pytest.raises(ValueError):
            gemini_llm.gemini_response(
                "SYSTEM",
                "bad-messages",
                stream=True,
            )

    def test_api_exception_returns_error_string(self, mock_gemini):
        mock_gemini.model.generate_content.side_effect = RuntimeError(
            "429 quota exceeded"
        )

        reply = router.get_llm_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
        )

        assert reply == gemini_llm.ERROR_RESPONSE

    def test_missing_api_key_returns_error_string(self, monkeypatch):
        monkeypatch.setattr(gemini_llm.st, "secrets", {})
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        reply = gemini_llm.gemini_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
        )

        assert reply == gemini_llm.ERROR_RESPONSE


class TestStreamingFallbackRegression:
    """Regression tests for safe streaming fallback after provider failures."""

    def test_primary_exception_before_content_falls_back(self, monkeypatch):
        calls = []

        def primary(*args, **kwargs):
            calls.append("primary")

            def generate():
                raise RuntimeError("primary failed before content")
                yield  # pragma: no cover

            return generate()

        def secondary(*args, **kwargs):
            calls.append("secondary")
            return iter(["secondary response"])

        monkeypatch.setattr(router, "_PROVIDERS", {
            "gemini": primary,
            "openai": secondary,
        })
        monkeypatch.setattr(router, "_FALLBACK_ORDER", ["gemini", "openai"])
        monkeypatch.setenv("LLM_PROVIDER", "gemini")

        chunks = list(router.get_llm_response(
            "SYSTEM", [{"role": "user", "content": "hello"}], stream=True
        ))

        assert chunks == ["secondary response"]
        assert calls == ["primary", "secondary"]

    def test_primary_partial_content_then_exception_does_not_fallback(
        self, monkeypatch
    ):
        calls = []

        def primary(*args, **kwargs):
            calls.append("primary")

            def generate():
                yield "first chunk"
                yield "second chunk"
                raise RuntimeError("primary interrupted")

            return generate()

        def secondary(*args, **kwargs):
            calls.append("secondary")
            return iter(["secondary response"])

        monkeypatch.setattr(router, "_PROVIDERS", {
            "gemini": primary,
            "openai": secondary,
        })
        monkeypatch.setattr(router, "_FALLBACK_ORDER", ["gemini", "openai"])
        monkeypatch.setenv("LLM_PROVIDER", "gemini")

        chunks = list(router.get_llm_response(
            "SYSTEM", [{"role": "user", "content": "hello"}], stream=True
        ))

        assert chunks == ["first chunk", "second chunk"]
        assert calls == ["primary"]

    def test_primary_error_marker_before_content_falls_back(self, monkeypatch):
        calls = []

        def primary(*args, **kwargs):
            calls.append("primary")
            return iter([router.ERROR_RESPONSE])

        def secondary(*args, **kwargs):
            calls.append("secondary")
            return iter(["secondary response"])

        monkeypatch.setattr(router, "_PROVIDERS", {
            "gemini": primary,
            "openai": secondary,
        })
        monkeypatch.setattr(router, "_FALLBACK_ORDER", ["gemini", "openai"])
        monkeypatch.setenv("LLM_PROVIDER", "gemini")

        chunks = list(router.get_llm_response(
            "SYSTEM", [{"role": "user", "content": "hello"}], stream=True
        ))

        assert chunks == ["secondary response"]
        assert calls == ["primary", "secondary"]

    def test_primary_partial_content_then_error_marker_stops_without_fallback(
        self, monkeypatch
    ):
        calls = []

        def primary(*args, **kwargs):
            calls.append("primary")
            return iter(["first chunk", "second chunk", router.ERROR_RESPONSE])

        def secondary(*args, **kwargs):
            calls.append("secondary")
            return iter(["secondary response"])

        monkeypatch.setattr(router, "_PROVIDERS", {
            "gemini": primary,
            "openai": secondary,
        })
        monkeypatch.setattr(router, "_FALLBACK_ORDER", ["gemini", "openai"])
        monkeypatch.setenv("LLM_PROVIDER", "gemini")

        chunks = list(router.get_llm_response(
            "SYSTEM", [{"role": "user", "content": "hello"}], stream=True
        ))

        assert chunks == ["first chunk", "second chunk"]
        assert router.ERROR_RESPONSE not in chunks
        assert calls == ["primary"]

    def test_secondary_partial_content_then_exception_does_not_retry(
        self, monkeypatch
    ):
        calls = []

        def primary(*args, **kwargs):
            calls.append("primary")
            return iter([router.ERROR_RESPONSE])

        def secondary(*args, **kwargs):
            calls.append("secondary")

            def generate():
                yield "secondary first chunk"
                raise RuntimeError("secondary interrupted")

            return generate()

        monkeypatch.setattr(router, "_PROVIDERS", {
            "gemini": primary,
            "openai": secondary,
        })
        monkeypatch.setattr(router, "_FALLBACK_ORDER", ["gemini", "openai"])
        monkeypatch.setenv("LLM_PROVIDER", "gemini")

        chunks = list(router.get_llm_response(
            "SYSTEM", [{"role": "user", "content": "hello"}], stream=True
        ))

        assert chunks == ["secondary first chunk"]
        assert router.ERROR_RESPONSE not in chunks
        assert calls == ["primary", "secondary"]

    def test_both_providers_fail_before_content_returns_error_marker(
        self, monkeypatch
    ):
        calls = []

        def primary(*args, **kwargs):
            calls.append("primary")
            return iter([router.ERROR_RESPONSE])

        def secondary(*args, **kwargs):
            calls.append("secondary")
            return iter([router.ERROR_RESPONSE])

        monkeypatch.setattr(router, "_PROVIDERS", {
            "gemini": primary,
            "openai": secondary,
        })
        monkeypatch.setattr(router, "_FALLBACK_ORDER", ["gemini", "openai"])
        monkeypatch.setenv("LLM_PROVIDER", "gemini")

        chunks = list(router.get_llm_response(
            "SYSTEM", [{"role": "user", "content": "hello"}], stream=True
        ))

        assert chunks == [router.ERROR_RESPONSE]
        assert calls == ["primary", "secondary"]

    def test_normal_streaming_is_unchanged(self, monkeypatch):
        calls = []

        def primary(*args, **kwargs):
            calls.append("primary")
            return iter(["chunk one", "chunk two", "chunk three"])

        def secondary(*args, **kwargs):
            calls.append("secondary")
            return iter(["unexpected fallback"])

        monkeypatch.setattr(router, "_PROVIDERS", {
            "gemini": primary,
            "openai": secondary,
        })
        monkeypatch.setattr(router, "_FALLBACK_ORDER", ["gemini", "openai"])
        monkeypatch.setenv("LLM_PROVIDER", "gemini")

        chunks = list(router.get_llm_response(
            "SYSTEM", [{"role": "user", "content": "hello"}], stream=True
        ))

        assert chunks == ["chunk one", "chunk two", "chunk three"]
        assert calls == ["primary"]
