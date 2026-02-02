import re

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def detect_mood(prediction: str, confidence: float) -> str:
    if prediction.lower() == "positive" and confidence > 0.6:
        return "Happy 🙂"
    elif prediction.lower() == "negative" and confidence > 0.6:
        return "Sad 😔"
    elif confidence < 0.5:
        return "Anxious 😟"
    else:
        return "Neutral 😐"

def calculate_stress(prediction: str, confidence: float) -> str:
    stress_score = 0

    if prediction.lower() == "negative":
        stress_score += 60
    else:
        stress_score += 20

    stress_score += int(confidence * 20)

    if stress_score >= 70:
        return "High 🔴"
    elif stress_score >= 40:
        return "Medium 🟠"
    else:
        return "Low 🟢"
