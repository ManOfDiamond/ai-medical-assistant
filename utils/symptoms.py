import re


EMERGENCY_DISCLAIMER = (
    "⚠️ **EMERGENCY**: If you are experiencing chest pain, "
    "difficulty breathing, or any life-threatening symptoms, "
    "call emergency services immediately."
)


SYMPTOM_INTAKE_FIELDS = (
    ("primary_symptom", "Primary symptom"),
    ("duration", "Duration"),
    ("severity", "Severity (1-10)"),
    ("age_group", "Age group"),
    ("medical_conditions", "Existing medical conditions"),
    ("additional_context", "Additional context"),
)


def format_symptom_intake(intake) -> str:
    """Format non-empty structured symptom intake fields for LLM context."""
    if not isinstance(intake, dict):
        return ""

    lines = []
    for field_name, label in SYMPTOM_INTAKE_FIELDS:
        value = intake.get(field_name)
        if value is None:
            continue
        value = str(value).strip()
        if value:
            lines.append(f"{label}: {value}")

    return "\n".join(lines)


def extract_symptoms(text):
    keywords = [
        "fever", "cough", "pain", "headache", "fatigue",
        "vomiting", "nausea", "dizziness", "breath",
        "infection", "diarrhea", "cold"
    ]
    text = text.lower()
    return [k for k in keywords if k in text]

RED_FLAGS = (
    "crushing chest pain", "chest pain", "chest pressure", "difficulty breathing",
    "shortness of breath", "can't breathe", "cannot breathe", "trouble breathing",
    "severe bleeding", "bleeding severely",
    "uncontrolled bleeding", "facial drooping", "one-sided weakness",
    "trouble speaking",
)

NEGATIONS = (
    "no ", "no sign of ", "not experiencing ", "not having ",
    "don't have ", "do not have ", "doesn't have ",
    "does not have ", "denies ", "without ",
)


def red_flag(text):
    text = text.lower().replace("’", "'")
    matches = []

    for phrase in RED_FLAGS:
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
        for match in pattern.finditer(text):
            position = match.start()
            if not _is_negated(text, position):
                matches.append((position, match.end(), phrase))

    matches.sort(key=lambda match: (match[0], -(match[1] - match[0])))
    found = []
    end = -1
    for start, match_end, phrase in matches:
        if start >= end:
            found.append(phrase)
            end = match_end

    return found


def _is_negated(text, position):
    before = text[max(0, position - 50):position]
    before = re.split(r"[.!?;,]|\b(?:and|but)\b", before)[-1]
    negations = sorted((wording.strip() for wording in NEGATIONS), key=len, reverse=True)
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(wording) for wording in negations) + r")(?!\w)"
    )
    matches = list(pattern.finditer(before))
    if not matches:
        return False

    words_after_negation = before[matches[-1].end():].split()
    return len(words_after_negation) <= 8
