"""Unit tests for utils/storage.py, and utils/symptoms.py."""


from utils import storage
from utils.symptoms import extract_symptoms, format_symptom_intake, red_flag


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
    def test_format_symptom_intake_ignores_empty_values(self):
        assert format_symptom_intake({
            "primary_symptom": "",
            "duration": "  ",
            "severity": None,
            "age_group": "",
            "medical_conditions": None,
            "additional_context": "",
        }) == ""

    def test_format_symptom_intake_supports_severity_range(self):
        for severity in range(1, 11):
            formatted = format_symptom_intake({"severity": severity})
            assert formatted == f"Severity (1-10): {severity}"

    def test_format_symptom_intake_preserves_other_fields(self):
        formatted = format_symptom_intake({
            "primary_symptom": "Headache",
            "duration": "2 days",
            "severity": 10,
            "age_group": "Adult",
            "medical_conditions": "Asthma",
            "additional_context": "Worse in the evening",
        })

        assert formatted == (
            "Primary symptom: Headache\n"
            "Duration: 2 days\n"
            "Severity (1-10): 10\n"
            "Age group: Adult\n"
            "Existing medical conditions: Asthma\n"
            "Additional context: Worse in the evening"
        )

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
