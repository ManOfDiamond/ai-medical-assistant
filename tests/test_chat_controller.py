"""Focused tests for chat-session transitions and symptom-intake prompts."""

import importlib
import sys
import types

import pytest


class _SessionState(dict):
    """Small stand-in supporting both attribute and key access."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


@pytest.fixture
def controller(monkeypatch):
    """Load the controller with a fake LLM router, avoiding provider imports."""
    fake_llm = types.ModuleType("llm")
    fake_router = types.ModuleType("llm.router")
    fake_router.get_llm_response = lambda *args, **kwargs: "Test response"
    fake_llm.router = fake_router
    monkeypatch.setitem(sys.modules, "llm", fake_llm)
    monkeypatch.setitem(sys.modules, "llm.router", fake_router)

    sys.modules.pop("controllers.chat_controller", None)
    loaded = importlib.import_module("controllers.chat_controller")
    monkeypatch.setattr(loaded, "save_sessions", lambda data: None)
    monkeypatch.setattr(loaded, "save_data", lambda data: None)
    return loaded


def _session(title, message):
    return {
        "title": title,
        "created_at": "2026-01-01T10:00:00",
        "updated_at": "2026-01-01T10:00:00",
        "messages": [{"role": "user", "content": message, "red_flags": []}],
    }


def _state(active_id="one"):
    return _SessionState(
        chat_sessions={
            "active_id": active_id,
            "sessions": {
                "one": _session("One", "Message one"),
                "two": _session("Two", "Message two"),
            },
        },
        messages=[],
        severity_trend=[],
        symptom_intake={"primary_symptom": "headache", "severity": 4},
    )


def test_switch_chat_clears_symptom_intake(controller, monkeypatch):
    state = _state()
    monkeypatch.setattr(controller.st, "session_state", state)

    controller.switch_chat("two")

    assert state.symptom_intake == {}
    assert state.chat_sessions["active_id"] == "two"
    assert state.messages[0]["content"] == "Message two"


def test_delete_active_chat_clears_symptom_intake(controller, monkeypatch):
    state = _state()
    monkeypatch.setattr(controller.st, "session_state", state)

    controller.delete_chat("one")

    assert state.symptom_intake == {}
    assert state.chat_sessions["active_id"] == "two"
    assert state.messages[0]["content"] == "Message two"


def test_delete_non_active_chat_preserves_symptom_intake(controller, monkeypatch):
    state = _state()
    monkeypatch.setattr(controller.st, "session_state", state)

    controller.delete_chat("two")

    assert state.symptom_intake == {"primary_symptom": "headache", "severity": 4}
    assert state.chat_sessions["active_id"] == "one"


def test_normal_message_and_retry_keep_same_chat_symptom_context(controller, monkeypatch):
    state = _state()
    state.messages = [{"role": "user", "content": "Earlier message"}]
    monkeypatch.setattr(controller.st, "session_state", state)
    prompts = []

    def fake_llm(prompt, messages, image=None, stream=False):
        prompts.append(prompt)
        return "Test response"

    monkeypatch.setattr(controller, "get_llm_response", fake_llm)

    controller.handle_user_message("New message")
    state.messages.append({"role": "assistant", "content": "Old response"})
    controller.handle_retry()

    assert len(prompts) == 2
    assert all("Primary symptom: headache" in prompt for prompt in prompts)
    assert all("Severity (1-10): 4" in prompt for prompt in prompts)
    assert state.symptom_intake == {"primary_symptom": "headache", "severity": 4}
