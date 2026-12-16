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
    "shortness of breath", "can't breathe", "severe bleeding",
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
        position = text.find(phrase)

        while position != -1:
            if not _is_negated(text, position):
                matches.append((position, position + len(phrase), phrase))
            position = text.find(phrase, position + len(phrase))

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
    for separator in ".!?;,":
        before = before.rsplit(separator, 1)[-1]

    if any(before.rstrip().endswith(wording.strip()) for wording in NEGATIONS):
        return True

    before = before.rstrip()
    if before.endswith(" or"):
        previous = before[:-3].rstrip()
        for phrase in RED_FLAGS:
            if previous.endswith(phrase):
                return _is_negated(previous, len(previous) - len(phrase))

    return False