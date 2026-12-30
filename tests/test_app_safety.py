import base64
import re
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from llm.gemini_llm import AUTH_ERROR_RESPONSE, ERROR_RESPONSE, StreamInterruptedError
from utils import db


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test")
    monkeypatch.setattr("controllers.chat_controller.get_llm_response", lambda *args, **kwargs: "Test reply")
    return AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10).run()


def click(app, label):
    next(b for b in app.button if label in b.label).click().run()
    assert not app.exception


def submit_account(app, name, mode="Log In", *, password="synthetic passphrase", confirm=None):
    app.radio[0].set_value(mode).run()
    app.text_input[0].set_value(name)
    app.text_input[1].set_value(password)
    if mode == "Sign Up":
        app.text_input[2].set_value(password if confirm is None else confirm)
    click(app, mode)


@pytest.mark.parametrize("confirm", ["", "different passphrase"])
def test_signup_mismatch_rejects_without_creating_account_and_allows_retry(app, confirm):
    db.init_db()
    submit_account(app, "Alice", "Sign Up", confirm=confirm)

    assert any("Passwords do not match" in e.value for e in app.error)
    assert db.get_user("alice") is None
    assert "user_id" not in app.session_state
    assert app.text_input[0].value == "Alice"

    app.text_input[2].set_value("synthetic passphrase")
    click(app, "Sign Up")
    assert app.session_state["user_id"] == db.login("alice", "synthetic passphrase")
    click(app, "Log Out")
    assert [field.label for field in app.text_input] == ["Username or email", "Password"]
    assert all(not field.value for field in app.text_input)


def test_signup_short_password_preserves_username(app):
    submit_account(app, "Alice", "Sign Up", password="short")

    assert any("at least 12 characters" in e.value for e in app.error)
    assert app.text_input[0].value == "Alice"
    assert db.get_user("alice") is None


def test_signup_duplicate_username_preserves_username(app):
    db.init_db()
    first = db.register("Alice", "synthetic passphrase")
    submit_account(app, "Alice", "Sign Up", password="another passphrase")

    assert any("already taken" in e.value for e in app.error)
    assert app.text_input[0].value == "Alice"
    assert db.login("alice", "synthetic passphrase") == first
    assert "user_id" not in app.session_state


def test_emergency_alert_persists_after_rerun(app):
    click(app, "Continue as Guest")
    app.chat_input[0].set_value("I have chest pain").run()

    assert any("EMERGENCY" in element.value for element in app.error)

    app.run()

    assert any("EMERGENCY" in element.value for element in app.error)


def test_symptom_severity_slider_defaults_to_one_and_supports_one_to_ten(app):
    click(app, "Continue as Guest")
    severity_slider = next(
        slider for slider in app.slider if slider.label == "Symptom severity"
    )
    assert severity_slider.value == 1
    assert severity_slider.min == 1
    assert severity_slider.max == 10
    assert severity_slider.step == 1


def test_logout_switch_export_and_clear(app):
    assert not app.chat_input and not app.sidebar.button
    submit_account(app, "Alice", "Sign Up")
    assert app.chat_input
    app.chat_input[0].set_value("Alice has a headache and fever").run()
    alice = app.session_state["user_id"]
    original = db.load(alice)
    page_key = app.sidebar.radio[0].key
    app.sidebar.radio[0].set_value("Health Dashboard").run()
    app.session_state["report_text"] = "Alice's PDF"
    app.session_state["symptom_intake"] = {"primary_symptom": "headache"}
    click(app, "Log Out")
    assert not app.chat_input and not app.get("iframe")
    for key in ("user_id", "messages", "chat_sessions", "severity_trend", "report_text", "symptom_intake"):
        assert key not in app.session_state

    submit_account(app, "Bob", "Sign Up")
    assert app.chat_input
    assert app.sidebar.radio[0].key != page_key
    assert app.sidebar.radio[0].value == "Medical Assistant"
    assert app.session_state["severity_trend"] == [] and not app.get("iframe")
    app.chat_input[0].set_value("Bob has a cough").run()
    bob = app.session_state["user_id"]
    assert original[0]["active_id"] not in app.session_state["chat_sessions"]["sessions"]
    links = re.findall(r'base64,([^"]+)', app.get("iframe")[0].proto.srcdoc)
    assert len(links) == 2
    for encoded in links:
        summary = base64.b64decode(encoded).decode()
        assert "Bob" in summary and "Alice" not in summary
    click(app, "Clear All Data")
    click(app, "Yes, Delete Everything")
    assert db.load(bob)[:2] == ({"active_id": None, "sessions": {}}, [])
    assert db.login("bob", "synthetic passphrase") == bob
    assert db.load(alice) == original

    click(app, "Log Out")
    submit_account(app, "Alice")
    assert app.chat_input
    assert "Alice has a headache and fever" in [item.value for item in app.markdown]
    assert app.session_state["severity_trend"] == [2]
    click(app, "↺")
    assert db.load(alice)[1] == [2]


def test_guest_never_creates_storage(app):
    click(app, "Continue as Guest")
    app.chat_input[0].set_value("Guest has a fever").run()
    assert app.session_state["severity_trend"] == [1]
    assert app.get("iframe")
    click(app, "Clear All Data")
    click(app, "Yes, Delete Everything")
    assert not app.session_state["messages"]
    click(app, "Log Out")
    assert not db.DB_PATH.exists()
    assert not list(Path.cwd().glob("*.json*"))


def test_stale_tab_does_not_restore_cleared_chats(app):
    submit_account(app, "Alice", "Sign Up")
    assert app.chat_input
    app.chat_input[0].set_value("Old question").run()
    db.clear(app.session_state["user_id"], app.session_state["version"])
    app.run()
    assert any("Another tab" in w.value for w in app.warning)
    assert not app.session_state["messages"] and not app.get("iframe")


def interrupted_stream():
    yield "Partial answer"
    raise StreamInterruptedError("Partial answer")


def count_reruns(monkeypatch):
    calls = []
    rerun = st.rerun

    def counting_rerun(*args, **kwargs):
        calls.append(args)
        rerun(*args, **kwargs)

    monkeypatch.setattr(st, "rerun", counting_rerun)
    return calls


@pytest.mark.parametrize("make_response, banner, partial", [
    (lambda: iter([ERROR_RESPONSE]), "trouble reaching the model", False),
    (lambda: iter([AUTH_ERROR_RESPONSE]), "API key is missing or invalid", False),
    (interrupted_stream, "interrupted partway through", True),
])
@pytest.mark.parametrize("retry", [False, True])
def test_chat_stream_error_stays_visible_and_is_not_saved(app, monkeypatch, make_response, banner, partial, retry):
    click(app, "Continue as Guest")
    if retry:
        app.chat_input[0].set_value("I have chest pain").run()
    saved = list(app.session_state["messages"])
    monkeypatch.setattr("controllers.chat_controller.get_llm_response", lambda *args, **kwargs: make_response())
    reruns = count_reruns(monkeypatch)
    if retry:
        click(app, "↺")
    else:
        app.chat_input[0].set_value("I have chest pain").run()

    assert not app.exception
    assert len(reruns) == 1
    assert sum(banner in e.value for e in app.error) == 1
    assert any("EMERGENCY" in e.value for e in app.error)
    assert [m.value for m in app.markdown].count("Partial answer") == partial
    messages = app.session_state["messages"]
    if retry:
        assert messages == saved
    else:
        assert [(m["role"], m["content"]) for m in messages] == [("user", "I have chest pain")]

    app.run()
    assert len(reruns) == 1
    assert not any(banner in e.value for e in app.error)
    assert "Partial answer" not in [m.value for m in app.markdown]
