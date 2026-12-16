def extract_symptoms(text):
    keywords = [
        "fever", "cough", "pain", "headache", "fatigue",
        "vomiting", "nausea", "dizziness", "breath",
        "infection", "diarrhea", "cold"
    ]
    text = text.lower()
    return [k for k in keywords if k in text]

def red_flag(text):
    """
    Deterministic red-flag symptom detector for emergency symptoms.
    Returns list of detected red-flag symptoms (empty list if none found).
    """
    red_flag_keywords = [
        # Cardiac
        "chest pain", "chest pressure", "chest tightness", "crushing chest pain",
        # Respiratory
        "difficulty breathing", "shortness of breath", "can't breathe", "cannot breathe",
        "gasping for air", "choking",
        # Hemorrhage
        "severe bleeding", "uncontrolled bleeding", "bleeding won't stop",
        "hemorrhaging", "blood loss",
        # Neurological / Stroke
        "sudden facial drooping", "facial droop", "one-sided weakness",
        "trouble speaking", "slurred speech", "sudden confusion",
        "loss of consciousness", "passed out", "fainted",
        # Other emergencies
        "severe allergic reaction", "anaphylaxis", "blue lips", "cyanosis"
    ]

    # Normalize text
    text = text.lower().replace("’", "'")
    
    # Denial patterns to check
    denials = [
        "no", "don't", "dont", "do not", "doesn't", "doesnt", 
        "not having", "no sign of", "denies", "without"
    ]

    detected = []
    
    for keyword in red_flag_keywords:
        if keyword in text:
            # Check if this keyword is negated
            keyword_pos = text.find(keyword)
            
            context_before = text[max(0, keyword_pos - 30):keyword_pos]
            
            is_negated = any(denial in context_before for denial in denials)
            
            if not is_negated:
                detected.append(keyword)
    
    return detected