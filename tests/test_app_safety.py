from pathlib import Path

from streamlit.testing.v1 import AppTest

from utils import storage


def test_emergency_alert_persists_after_rerun(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        "llm.router.get_llm_response",
        lambda *args, **kwargs: "Test response",
    )
    monkeypatch.setattr(storage, "DATA_FILE", str(tmp_path / "health_data.json"))
    monkeypatch.setattr(storage, "CHAT_FILE", str(tmp_path / "chat_sessions.json"))

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run()
    app.chat_input[0].set_value("I have chest pain").run()

    assert any("EMERGENCY" in element.value for element in app.error)

    app.run()

    assert any("EMERGENCY" in element.value for element in app.error)
