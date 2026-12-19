"""Mocked tests for llm/router.py and llm/gemini_llm.py (no live API calls)."""

import io
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import types
from PIL import Image

from llm import gemini_llm, openai_llm, router


def _patch_genai_client(monkeypatch):
    """Replace genai.Client with a factory returning a MagicMock client."""
    configured_keys = []
    mock_client = MagicMock()

    def make_client(api_key=None, **kwargs):
        configured_keys.append(api_key)
        return mock_client

    monkeypatch.setattr(gemini_llm.genai, "Client", make_client)
    return mock_client, configured_keys


def _png_image():
    """Return a tiny in-memory PIL image (no format, like a generated image)."""
    return Image.new("RGB", (2, 2), color="red")


def _jpeg_image():
    """Return a tiny PIL image loaded from JPEG bytes (format == 'JPEG')."""
    buf = io.BytesIO()
    Image.new("RGB", (2, 2), color="blue").save(buf, format="JPEG")
    buf.seek(0)
    return Image.open(buf)


@pytest.fixture
def mock_gemini(monkeypatch):
    """Patch st.secrets and genai.Client."""
    monkeypatch.setattr(
        gemini_llm.st,
        "secrets",
        {"GEMINI_API_KEY": "fake-secret-key"},
    )
    mock_client, configured_keys = _patch_genai_client(monkeypatch)

    return SimpleNamespace(
        client=mock_client,
        models=mock_client.models,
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
        mock_gemini.models.generate_content.return_value = SimpleNamespace(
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

        reply = router.get_llm_response(
            "SYSTEM",
            messages,
            image=_png_image(),
        )

        assert reply == "Stay hydrated."
        assert mock_gemini.configured_keys == ["fake-secret-key"]

        call = mock_gemini.models.generate_content.call_args
        assert call.kwargs["model"] == gemini_llm.DEFAULT_GEMINI_MODEL

        called_parts = call.kwargs["contents"]
        assert called_parts[:3] == [
            "SYSTEM",
            "I have a fever.",
            "Rest and monitor temperature.",
        ]

        image_part = called_parts[3]
        assert isinstance(image_part, types.Part)
        assert image_part.inline_data.mime_type == "image/png"
        assert image_part.inline_data.data.startswith(b"\x89PNG")
        assert len(called_parts) == 4

    def test_text_only_request_uses_model_per_call(self, mock_gemini):
        mock_gemini.models.generate_content.return_value = SimpleNamespace(
            text="Text reply"
        )

        reply = gemini_llm.gemini_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
        )

        assert reply == "Text reply"
        mock_gemini.models.generate_content.assert_called_once_with(
            model=gemini_llm.DEFAULT_GEMINI_MODEL,
            contents=["SYSTEM", "hi"],
        )

    def test_jpeg_image_keeps_jpeg_mime_type(self, mock_gemini):
        mock_gemini.models.generate_content.return_value = SimpleNamespace(
            text="OK"
        )

        gemini_llm.gemini_response(
            "SYSTEM",
            [{"role": "user", "content": "What is this rash?"}],
            image=_jpeg_image(),
        )

        image_part = (
            mock_gemini.models.generate_content.call_args.kwargs["contents"][-1]
        )
        assert image_part.inline_data.mime_type == "image/jpeg"
        assert image_part.inline_data.data.startswith(b"\xff\xd8")

    def test_empty_response_returns_fallback_message(self, mock_gemini):
        mock_gemini.models.generate_content.return_value = SimpleNamespace(
            text=""
        )

        reply = gemini_llm.gemini_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
        )

        assert reply == gemini_llm.EMPTY_RESPONSE

    def test_env_fallback_when_secrets_missing(self, monkeypatch):
        monkeypatch.setattr(gemini_llm.st, "secrets", {})
        monkeypatch.setenv("GEMINI_API_KEY", "env-fallback-key")

        mock_client, configured_keys = _patch_genai_client(monkeypatch)
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text="OK"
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
        mock_gemini.models.generate_content.return_value = SimpleNamespace(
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

        mock_gemini.models.generate_content.side_effect = RuntimeError(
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

        mock_gemini.models.generate_content.side_effect = RuntimeError(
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

        mock_gemini.models.generate_content_stream.side_effect = RuntimeError(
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

        mock_gemini.models.generate_content.return_value = SimpleNamespace(
            text="Stay hydrated."
        )

        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")

        reply = router.get_llm_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
            image=_png_image(),
        )

        assert reply == "Stay hydrated."


class TestStreaming:

    def test_streaming_yields_non_empty_chunks(self, mock_gemini):
        mock_gemini.models.generate_content_stream.return_value = iter(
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

        mock_gemini.models.generate_content_stream.assert_called_once_with(
            model=gemini_llm.DEFAULT_GEMINI_MODEL,
            contents=["SYSTEM", "fever"],
        )
        mock_gemini.models.generate_content.assert_not_called()

    def test_streaming_with_image_sends_image_part(self, mock_gemini):
        mock_gemini.models.generate_content_stream.return_value = iter(
            [SimpleNamespace(text="Looks like a mild rash.")]
        )

        chunks = list(
            gemini_llm.gemini_response(
                "SYSTEM",
                [{"role": "user", "content": "What is this?"}],
                image=_png_image(),
                stream=True,
            )
        )

        assert chunks == ["Looks like a mild rash."]
        contents = (
            mock_gemini.models.generate_content_stream.call_args.kwargs["contents"]
        )
        assert contents[:2] == ["SYSTEM", "What is this?"]
        assert contents[2].inline_data.mime_type == "image/png"

    def test_streaming_empty_yields_fallback(self, mock_gemini):
        mock_gemini.models.generate_content_stream.return_value = iter(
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
        mock_gemini.models.generate_content_stream.side_effect = RuntimeError(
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
        mock_gemini.models.generate_content_stream.return_value = [
            SimpleNamespace(text="chunk1")
        ]

        generator = gemini_llm.gemini_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
            stream=True,
        )
        chunks = list(generator)

        assert chunks == ["chunk1"]
        called_kwargs = (
            mock_gemini.models.generate_content_stream.call_args.kwargs
        )
        assert called_kwargs.get("model") is gemini_llm.DEFAULT_GEMINI_MODEL

    def test_transient_error_before_content_is_retried(self, mock_gemini, monkeypatch):
        sleeps = []
        monkeypatch.setattr(gemini_llm.time, "sleep", lambda s: sleeps.append(s))

        # First two calls raise transient 429 error, third succeeds
        mock_gemini.models.generate_content_stream.side_effect = [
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
        assert mock_gemini.models.generate_content_stream.call_count == 3

    def test_transient_error_after_content_not_retried(self, mock_gemini, monkeypatch):
        sleeps = []
        monkeypatch.setattr(gemini_llm.time, "sleep", lambda s: sleeps.append(s))

        def mock_generate(*args, **kwargs):
            yield SimpleNamespace(text="First chunk")
            raise RuntimeError("429 Rate Limit during stream")

        mock_gemini.models.generate_content_stream.side_effect = mock_generate

        generator = gemini_llm.gemini_response(
            "SYSTEM",
            [{"role": "user", "content": "hi"}],
            stream=True,
        )

        with pytest.raises(gemini_llm.StreamInterruptedError) as exc_info:
            list(generator)

        assert exc_info.value.partial_text == "First chunk"
        assert len(sleeps) == 0  # No retry after partial content
        assert mock_gemini.models.generate_content_stream.call_count == 1

    def test_permanent_error_not_retried(self, mock_gemini, monkeypatch):
        sleeps = []
        monkeypatch.setattr(gemini_llm.time, "sleep", lambda s: sleeps.append(s))

        mock_gemini.models.generate_content_stream.side_effect = RuntimeError(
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
        assert mock_gemini.models.generate_content_stream.call_count == 1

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
        mock_gemini.models.generate_content.side_effect = RuntimeError(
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
