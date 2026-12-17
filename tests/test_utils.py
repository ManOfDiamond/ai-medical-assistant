"""Unit tests for utils/env_manager.py, utils/storage.py, and utils/symptoms.py."""

import os

from utils import env_manager, storage
from utils.symptoms import extract_symptoms, red_flag


class TestEnvManager:
    def test_save_key_creates_env_and_sets_environ(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("TEST_API_KEY", raising=False)

        env_manager.save_key("TEST_API_KEY", "secret-123")

        assert os.environ["TEST_API_KEY"] == "secret-123"
        env_content = (tmp_path / ".env").read_text(encoding="utf-8")
        assert "TEST_API_KEY=secret-123" in env_content

    def test_save_key_updates_existing_and_preserves_others(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("KEY_A", raising=False)
        monkeypatch.delenv("KEY_B", raising=False)
        (tmp_path / ".env").write_text("KEY_A=old\nKEY_B=keep\n", encoding="utf-8")

        env_manager.save_key("KEY_A", "new")

        lines = (tmp_path / ".env").read_text(encoding="utf-8").splitlines()
        assert "KEY_A=new" in lines
        assert "KEY_B=keep" in lines
        assert sum(1 for line in lines if line.startswith("KEY_A=")) == 1
        assert os.environ["KEY_A"] == "new"


class TestStorage:
    def test_load_data_returns_empty_when_missing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(storage, "DATA_FILE", str(tmp_path / "missing.json"))
        assert storage.load_data() == []

    def test_load_data_handles_corrupt_json(self, tmp_path, monkeypatch):
        data_file = tmp_path / "health_data.json"
        data_file.write_text("{not valid json", encoding="utf-8")
        monkeypatch.setattr(storage, "DATA_FILE", str(data_file))

        assert storage.load_data() == []

    def test_save_and_load_round_trip(self, tmp_path, monkeypatch):
        data_file = tmp_path / "health_data.json"
        monkeypatch.setattr(storage, "DATA_FILE", str(data_file))

        payload = [1, 3, 2]
        storage.save_data(payload)

        assert storage.load_data() == payload


class TestSymptoms:
    def test_extract_symptoms_case_insensitive(self):
        found = extract_symptoms("Patient reports high FEVER, mild Cough, and Headache.")
        assert found == ["fever", "cough", "headache"]

    def test_extract_symptoms_no_matches(self):
        assert extract_symptoms("Feeling completely fine after rest.") == []

    def test_extract_symptoms_empty_input(self):
        assert extract_symptoms("") == []

    def test_red_flag_detects_emergency_symptoms(self):
        assert red_flag("I have chest pain and trouble speaking.") == [
            "chest pain", "trouble speaking"
        ]

    def test_red_flag_detects_common_phrase_variants(self):
        assert red_flag(
            "I cannot breathe, have trouble breathing, and am bleeding severely."
        ) == ["cannot breathe", "trouble breathing", "bleeding severely"]

    def test_red_flag_ignores_negated_symptoms(self):
        assert red_flag("I am not experiencing chest pain.") == []
        assert red_flag("I don't have chest pain or difficulty breathing.") == []
        assert red_flag("I don't have crushing chest pain.") == []
        assert red_flag("I am not sure whether this is chest pain.") == ["chest pain"]
        assert red_flag("I don't have a headache and severe chest pain.") == ["chest pain"]

    def test_red_flag_requires_phrase_boundaries(self):
        assert red_flag("I have chest paint.") == []

    def test_red_flag_prefers_longest_overlapping_match(self):
        assert red_flag("I have crushing chest pain.") == ["crushing chest pain"]

    def test_red_flag_keeps_emergency_in_mixed_text(self):
        assert red_flag(
            "I don't have chest pain, but I have a headache and can't breathe."
        ) == ["can't breathe"]
