"""Unit tests for chat-session persistence in utils/storage.py."""

import json

import pytest

from utils import storage


@pytest.fixture
def chat_file(tmp_path, monkeypatch):
    path = tmp_path / "chat_sessions.json"
    monkeypatch.setattr(storage, "CHAT_FILE", str(path))
    return path


class TestLoadSessions:
    def test_missing_file_returns_empty_state(self, chat_file):
        data, warning = storage.load_sessions()

        assert data == {"active_id": None, "sessions": {}}
        assert warning is None
        assert not chat_file.exists()

    def test_corrupted_json_is_backed_up_and_reset(self, chat_file):
        chat_file.write_text("{not valid json", encoding="utf-8")

        data, warning = storage.load_sessions()

        assert data == {"active_id": None, "sessions": {}}
        assert warning
        backup = chat_file.with_name("chat_sessions.json.bak")
        assert backup.read_text(encoding="utf-8") == "{not valid json"
        assert not chat_file.exists()

    def test_wrong_shape_is_treated_as_corrupted(self, chat_file):
        chat_file.write_text("[1, 2, 3]", encoding="utf-8")

        data, warning = storage.load_sessions()

        assert data == {"active_id": None, "sessions": {}}
        assert warning
        assert chat_file.with_name("chat_sessions.json.bak").exists()

    @staticmethod
    def _write_sessions(chat_file, sessions, active_id=None):
        chat_file.write_text(
            json.dumps({"active_id": active_id, "sessions": sessions}), encoding="utf-8"
        )

    @staticmethod
    def _valid_session(title="Headache"):
        return {
            "title": title,
            "created_at": "2026-01-01T10:00:00",
            "updated_at": "2026-01-02T10:00:00",
            "messages": [{"role": "user", "content": "I have a headache"}],
        }

    def test_session_missing_title_gets_default(self, chat_file):
        session = self._valid_session()
        del session["title"]
        self._write_sessions(chat_file, {"a": session}, active_id="a")

        data, warning = storage.load_sessions()

        assert warning is None
        assert data["active_id"] == "a"
        assert data["sessions"]["a"]["title"] == "Untitled chat"
        assert data["sessions"]["a"]["messages"] == [
            {"role": "user", "content": "I have a headache", "red_flags": []}
        ]
        assert chat_file.exists()

    def test_wrong_typed_title_gets_default(self, chat_file):
        session = self._valid_session()
        session["title"] = 123
        self._write_sessions(chat_file, {"a": session})

        data, _ = storage.load_sessions()

        assert data["sessions"]["a"]["title"] == "Untitled chat"

    def test_session_missing_updated_at_uses_created_at(self, chat_file):
        session = self._valid_session()
        del session["updated_at"]
        self._write_sessions(chat_file, {"a": session})

        data, warning = storage.load_sessions()

        assert warning is None
        assert data["sessions"]["a"]["updated_at"] == "2026-01-01T10:00:00"

    def test_session_missing_both_timestamps_uses_now(self, chat_file):
        session = self._valid_session()
        del session["updated_at"]
        del session["created_at"]
        self._write_sessions(chat_file, {"a": session})

        data, _ = storage.load_sessions()

        loaded = data["sessions"]["a"]
        assert isinstance(loaded["created_at"], str) and loaded["created_at"]
        assert loaded["updated_at"] == loaded["created_at"]

    def test_non_dict_session_entry_is_skipped(self, chat_file):
        self._write_sessions(
            chat_file, {"good": self._valid_session(), "bad": "not a session"}, active_id="bad"
        )

        data, warning = storage.load_sessions()

        assert list(data["sessions"]) == ["good"]
        assert data["active_id"] is None
        assert warning
        assert chat_file.with_name("chat_sessions.json.bak").exists()

    def test_mix_of_valid_and_invalid_sessions_keeps_valid_ones(self, chat_file):
        no_title = self._valid_session()
        del no_title["title"]
        sessions = {
            "valid1": self._valid_session("First"),
            "valid2": self._valid_session("Second"),
            "repaired": no_title,
            "not_dict": ["a", "list"],
            "no_messages": {"title": "x", "created_at": "2026-01-01", "updated_at": "2026-01-01"},
            "messages_not_list": {**self._valid_session(), "messages": "hello"},
            "bad_message": {**self._valid_session(), "messages": [{"role": "user"}]},
            "message_not_dict": {**self._valid_session(), "messages": ["hi"]},
        }
        self._write_sessions(chat_file, sessions, active_id="valid2")

        data, warning = storage.load_sessions()

        # Sessions whose messages were all unreadable are kept, as empty chats.
        assert set(data["sessions"]) == {
            "valid1", "valid2", "repaired", "bad_message", "message_not_dict"
        }
        assert data["sessions"]["valid1"]["messages"] == [
            {"role": "user", "content": "I have a headache", "red_flags": []}
        ]
        assert data["sessions"]["repaired"]["title"] == "Untitled chat"
        assert data["sessions"]["bad_message"]["messages"] == []
        assert data["sessions"]["message_not_dict"]["messages"] == []
        assert data["active_id"] == "valid2"
        assert warning == (
            "3 saved chats and 2 messages could not be read and were skipped (a backup was kept)."
        )
        assert chat_file.with_name("chat_sessions.json.bak").exists()

    def test_skipped_sessions_are_backed_up_before_next_save(self, chat_file):
        self._write_sessions(
            chat_file, {"good": self._valid_session(), "bad1": 42, "bad2": {"messages": "x"}}
        )
        original = chat_file.read_text(encoding="utf-8")

        data, warning = storage.load_sessions()

        assert warning == "2 saved chats could not be read and were skipped (a backup was kept)."
        backup = chat_file.with_name("chat_sessions.json.bak")
        assert backup.read_text(encoding="utf-8") == original
        # The original file stays in place with its valid session.
        assert chat_file.exists()

        storage.save_sessions(data)

        # Saving rewrites the main file without the skipped sessions, but the
        # backup still holds them.
        assert set(json.loads(chat_file.read_text(encoding="utf-8"))["sessions"]) == {"good"}
        assert backup.read_text(encoding="utf-8") == original

    def test_repaired_sessions_alone_make_no_backup(self, chat_file):
        session = self._valid_session()
        del session["title"]
        self._write_sessions(chat_file, {"a": session})

        _, warning = storage.load_sessions()

        assert warning is None
        assert not chat_file.with_name("chat_sessions.json.bak").exists()

    # ---- message-level normalisation ----

    def _load_messages(self, chat_file, messages):
        session = {**self._valid_session(), "messages": messages}
        self._write_sessions(chat_file, {"a": session}, active_id="a")
        data, warning = storage.load_sessions()
        return data, warning

    def test_valid_message_gets_empty_red_flags_without_backup(self, chat_file):
        data, warning = self._load_messages(
            chat_file, [{"role": "assistant", "content": "Rest and hydrate."}]
        )

        assert data["sessions"]["a"]["messages"] == [
            {"role": "assistant", "content": "Rest and hydrate.", "red_flags": []}
        ]
        assert warning is None
        assert not chat_file.with_name("chat_sessions.json.bak").exists()

    def test_non_string_content_is_dropped(self, chat_file):
        data, warning = self._load_messages(
            chat_file,
            [
                {"role": "user", "content": 42},
                {"role": "user", "content": {"text": "hi"}},
                {"role": "user", "content": None},
            ],
        )

        assert data["sessions"]["a"]["messages"] == []
        assert data["active_id"] == "a"  # the session itself is kept
        assert warning == "3 messages could not be read and were skipped (a backup was kept)."
        assert chat_file.with_name("chat_sessions.json.bak").exists()

    def test_invalid_role_is_dropped(self, chat_file):
        data, warning = self._load_messages(
            chat_file,
            [
                {"role": "system", "content": "You are a doctor"},
                {"role": "User", "content": "hi"},
                {"role": ["user"], "content": "hi"},
            ],
        )

        assert data["sessions"]["a"]["messages"] == []
        assert "3 messages" in warning
        assert chat_file.with_name("chat_sessions.json.bak").exists()

    def test_message_that_is_not_a_dict_is_dropped(self, chat_file):
        data, warning = self._load_messages(
            chat_file, ["hello", 7, None, ["user", "hi"], {"role": "user", "content": "kept"}]
        )

        assert data["sessions"]["a"]["messages"] == [
            {"role": "user", "content": "kept", "red_flags": []}
        ]
        assert warning == "4 messages could not be read and were skipped (a backup was kept)."

    def test_red_flags_as_string_becomes_empty_list(self, chat_file):
        data, warning = self._load_messages(
            chat_file, [{"role": "user", "content": "chest pain", "red_flags": "chest pain"}]
        )
        original_text = chat_file.with_name("chat_sessions.json.bak").read_text(encoding="utf-8")

        assert data["sessions"]["a"]["messages"] == [
            {"role": "user", "content": "chest pain", "red_flags": []}
        ]
        # The unreadable flag value is not lost silently: warned and backed up.
        assert warning == "1 emergency flag could not be read and was skipped (a backup was kept)."
        assert '"red_flags": "chest pain"' in original_text

    def test_red_flags_wrong_type_or_null(self, chat_file):
        data, warning = self._load_messages(
            chat_file,
            [
                {"role": "user", "content": "a", "red_flags": None},
                {"role": "user", "content": "b", "red_flags": {"x": 1}},
            ],
        )

        assert [m["red_flags"] for m in data["sessions"]["a"]["messages"]] == [[], []]
        # None held nothing; the dict did.
        assert warning == "1 emergency flag could not be read and was skipped (a backup was kept)."

    def test_red_flags_list_keeps_only_strings(self, chat_file):
        data, warning = self._load_messages(
            chat_file,
            [
                {
                    "role": "user",
                    "content": "chest pain and fainting",
                    "red_flags": ["chest pain", 3, None, {"flag": "x"}, ["nested"], "", "  ", "fainting"],
                }
            ],
        )

        assert data["sessions"]["a"]["messages"][0]["red_flags"] == ["chest pain", "fainting"]
        assert warning == "6 emergency flags could not be read and were skipped (a backup was kept)."
        # The repaired flags render the way chat_view does it.
        assert ", ".join(data["sessions"]["a"]["messages"][0]["red_flags"]) == "chest pain, fainting"

    def test_mixed_session_keeps_valid_messages_in_order(self, chat_file):
        messages = [
            {"role": "user", "content": "I have chest pain", "red_flags": ["chest pain"]},
            {"role": "assistant", "content": 123},
            "garbage",
            {"role": "assistant", "content": "Call emergency services.", "timestamp": "2026-01-01"},
            {"role": "bot", "content": "nope"},
            {"role": "user", "content": "Thanks", "red_flags": "oops"},
            {"content": "no role"},
        ]
        data, warning = self._load_messages(chat_file, messages)
        original = chat_file.with_name("chat_sessions.json.bak").read_text(encoding="utf-8")

        assert data["sessions"]["a"]["messages"] == [
            {"role": "user", "content": "I have chest pain", "red_flags": ["chest pain"]},
            # Fields the UI does not read are passed through untouched.
            {
                "role": "assistant",
                "content": "Call emergency services.",
                "timestamp": "2026-01-01",
                "red_flags": [],
            },
            {"role": "user", "content": "Thanks", "red_flags": []},
        ]
        assert data["active_id"] == "a"
        assert warning == (
            "4 messages and 1 emergency flag could not be read and were skipped (a backup was kept)."
        )
        assert json.loads(original)["sessions"]["a"]["messages"] == messages

        # The dropped messages survive the next save in the backup.
        storage.save_sessions(data)
        assert len(json.loads(chat_file.read_text(encoding="utf-8"))["sessions"]["a"]["messages"]) == 3
        assert chat_file.with_name("chat_sessions.json.bak").read_text(encoding="utf-8") == original

    def test_skipped_sessions_and_messages_share_one_warning(self, chat_file):
        self._write_sessions(
            chat_file,
            {
                "good": self._valid_session(),
                "bad": 42,
                "partly_bad": {**self._valid_session(), "messages": [{"role": "user", "content": 1}]},
            },
        )

        data, warning = storage.load_sessions()

        assert set(data["sessions"]) == {"good", "partly_bad"}
        assert warning == (
            "1 saved chat and 1 message could not be read and were skipped (a backup was kept)."
        )

    def test_save_leaves_no_temp_file(self, chat_file):
        data, _ = storage.load_sessions()
        storage.create_session(data)
        storage.save_sessions(data)

        assert chat_file.exists()
        assert not chat_file.with_name("chat_sessions.json.tmp").exists()


class TestSessionManagement:
    def test_create_session_becomes_active(self, chat_file):
        data, _ = storage.load_sessions()

        session_id = storage.create_session(data)

        assert data["active_id"] == session_id
        session = data["sessions"][session_id]
        assert session["title"] == storage.DEFAULT_TITLE
        assert session["messages"] == []
        assert session["created_at"] and session["updated_at"]

    def test_get_active_session_creates_one_when_empty(self, chat_file):
        data, _ = storage.load_sessions()

        session = storage.get_active_session(data)

        assert data["active_id"] in data["sessions"]
        assert data["sessions"][data["active_id"]] is session

    def test_switch_session(self, chat_file):
        data, _ = storage.load_sessions()
        first = storage.create_session(data)
        storage.create_session(data)

        storage.set_active_session(data, first)

        assert data["active_id"] == first

    def test_switch_to_unknown_session_raises(self, chat_file):
        data, _ = storage.load_sessions()
        storage.create_session(data)

        with pytest.raises(KeyError):
            storage.set_active_session(data, "nope")

    def test_rename_session(self, chat_file):
        data, _ = storage.load_sessions()
        session_id = storage.create_session(data)

        storage.rename_session(data, session_id, "  Knee pain  ")

        assert data["sessions"][session_id]["title"] == "Knee pain"

    def test_rename_to_blank_keeps_old_title(self, chat_file):
        data, _ = storage.load_sessions()
        session_id = storage.create_session(data)
        storage.rename_session(data, session_id, "Knee pain")

        storage.rename_session(data, session_id, "   ")

        assert data["sessions"][session_id]["title"] == "Knee pain"

    def test_delete_inactive_session_keeps_active(self, chat_file):
        data, _ = storage.load_sessions()
        first = storage.create_session(data)
        second = storage.create_session(data)

        storage.delete_session(data, first)

        assert first not in data["sessions"]
        assert data["active_id"] == second

    def test_delete_active_session_switches_to_another(self, chat_file):
        data, _ = storage.load_sessions()
        first = storage.create_session(data)
        second = storage.create_session(data)

        storage.delete_session(data, second)

        assert data["active_id"] == first

    def test_delete_last_session_creates_fresh_one(self, chat_file):
        data, _ = storage.load_sessions()
        only = storage.create_session(data)

        storage.delete_session(data, only)

        assert only not in data["sessions"]
        assert len(data["sessions"]) == 1
        assert data["active_id"] in data["sessions"]

    def test_append_message_sets_title_from_first_user_message(self, chat_file):
        data, _ = storage.load_sessions()
        session_id = storage.create_session(data)

        storage.append_message(data, session_id, {"role": "user", "content": "I have had a headache for three days now and it is getting worse"})
        storage.append_message(data, session_id, {"role": "assistant", "content": "Sorry to hear that."})
        storage.append_message(data, session_id, {"role": "user", "content": "Second question"})

        session = data["sessions"][session_id]
        assert len(session["messages"]) == 3
        assert session["title"].startswith("I have had a headache")
        assert len(session["title"]) <= storage.TITLE_MAX_LEN + 1  # + ellipsis

    def test_append_message_keeps_renamed_title(self, chat_file):
        data, _ = storage.load_sessions()
        session_id = storage.create_session(data)
        storage.rename_session(data, session_id, "My chat")

        storage.append_message(data, session_id, {"role": "user", "content": "Hello"})

        assert data["sessions"][session_id]["title"] == "My chat"

    def test_replace_messages(self, chat_file):
        data, _ = storage.load_sessions()
        session_id = storage.create_session(data)
        storage.append_message(data, session_id, {"role": "user", "content": "Hi"})
        storage.append_message(data, session_id, {"role": "assistant", "content": "Old"})

        storage.replace_messages(data, session_id, [{"role": "user", "content": "Hi"}])

        assert data["sessions"][session_id]["messages"] == [{"role": "user", "content": "Hi"}]

    def test_persistence_across_fresh_load(self, chat_file):
        data, _ = storage.load_sessions()
        first = storage.create_session(data)
        storage.append_message(data, first, {"role": "user", "content": "I have chest pain", "red_flags": ["chest pain"]})
        second = storage.create_session(data)
        storage.rename_session(data, second, "Other")
        storage.set_active_session(data, first)
        storage.save_sessions(data)

        reloaded, warning = storage.load_sessions()

        assert warning is None
        assert reloaded == data
        assert reloaded["active_id"] == first
        assert reloaded["sessions"][first]["messages"][0]["red_flags"] == ["chest pain"]
        assert reloaded["sessions"][second]["title"] == "Other"

    def test_chat_storage_is_separate_from_severity_data(self, chat_file, tmp_path, monkeypatch):
        monkeypatch.setattr(storage, "DATA_FILE", str(tmp_path / "health_data.json"))
        storage.save_data([1, 2])
        data, _ = storage.load_sessions()
        storage.create_session(data)
        storage.save_sessions(data)

        assert storage.load_data() == [1, 2]
        assert json.loads(chat_file.read_text(encoding="utf-8"))["sessions"]


class TestExports:
    def _session(self):
        return {
            "title": "Headache",
            "created_at": "2026-12-20T10:00:00",
            "updated_at": "2026-12-20T10:05:00",
            "messages": [
                {"role": "user", "content": "I have a headache", "red_flags": []},
                {"role": "assistant", "content": "Drink water and rest."},
            ],
        }

    def test_export_markdown(self):
        md = storage.export_markdown(self._session())

        assert md.startswith("# Headache")
        assert "2026-12-20" in md
        assert "**You:** I have a headache" in md
        assert "**Assistant:** Drink water and rest." in md
        assert "educational" in md.lower()

    def test_export_markdown_includes_emergency_flags(self):
        session = self._session()
        session["messages"][0]["red_flags"] = ["chest pain"]

        assert "chest pain" in storage.export_markdown(session)

    def test_export_json(self):
        session = self._session()

        exported = json.loads(storage.export_json(session))

        assert exported["title"] == "Headache"
        assert exported["created_at"] == "2026-12-20T10:00:00"
        assert exported["messages"] == session["messages"]


class TestChatUI:
    """End-to-end checks of the sidebar and chat wiring with Streamlit's AppTest."""

    @pytest.fixture
    def app_env(self, chat_file, tmp_path, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.setattr("llm.router.get_llm_response", lambda *args, **kwargs: "Test response")
        monkeypatch.setattr(storage, "DATA_FILE", str(tmp_path / "health_data.json"))
        return chat_file

    def _new_app(self):
        from pathlib import Path
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parents[1] / "app.py"
        return AppTest.from_file(str(app_path)).run()

    def test_chat_and_emergency_alert_survive_reload(self, app_env):
        app = self._new_app()
        app.chat_input[0].set_value("I have chest pain").run()

        reloaded = self._new_app()  # fresh session, like a browser reload

        texts = [m.value for m in reloaded.markdown]
        assert "I have chest pain" in texts
        assert "Test response" in texts
        assert any("EMERGENCY" in e.value for e in reloaded.error)
        assert len(reloaded.get("download_button")) == 2

    def test_new_chat_switch_rename_and_delete(self, app_env):
        app = self._new_app()
        app.chat_input[0].set_value("First question").run()
        app.sidebar.button[0].click().run()  # ➕ New Chat

        assert len(app.sidebar.selectbox[0].options) == 2
        assert "First question" not in [m.value for m in app.markdown]

        first_id = next(
            sid for sid, s in storage.load_sessions()[0]["sessions"].items() if s["messages"]
        )
        app.sidebar.selectbox[0].set_value(first_id).run()
        assert "First question" in [m.value for m in app.markdown]

        data, _ = storage.load_sessions()
        assert data["active_id"] == first_id

        app.text_input(key=f"rename_{first_id}").set_value("Renamed chat")
        app.button(key=f"rename_save_{first_id}").click().run()
        assert storage.load_sessions()[0]["sessions"][first_id]["title"] == "Renamed chat"

        app.button(key="delete_chat").click().run()
        next(b for b in app.button if b.label == "Yes, Delete Chat").click().run()

        data, _ = storage.load_sessions()
        assert first_id not in data["sessions"]
        assert len(data["sessions"]) == 1
        assert "First question" not in [m.value for m in app.markdown]

    def test_corrupted_file_shows_warning(self, app_env):
        app_env.write_text("{broken", encoding="utf-8")

        app = self._new_app()

        assert not app.exception
        assert any("could not be read" in w.value for w in app.warning)
        assert app_env.with_name("chat_sessions.json.bak").exists()

    def test_clear_all_data_removes_saved_chats(self, app_env):
        app = self._new_app()
        app.chat_input[0].set_value("Private question").run()
        app_env.with_name("chat_sessions.json.bak").write_text("old", encoding="utf-8")

        next(b for b in app.sidebar.button if "Clear All Data" in b.label).click().run()
        next(b for b in app.button if b.label == "Yes, Delete Everything").click().run()

        assert not app_env.with_name("chat_sessions.json.bak").exists()
        assert "Private question" not in [m.value for m in app.markdown]
        reloaded = self._new_app()
        assert "Private question" not in [m.value for m in reloaded.markdown]
