from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import os

# --------------------------------------------------
# Import utility functions
# --------------------------------------------------
from backend.utils import clean_text, detect_mood, calculate_stress

# --------------------------------------------------
# Load ML model and vectorizer
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

# --------------------------------------------------
# Initialize FastAPI app
# --------------------------------------------------
app = FastAPI(
    title="MindDecode API",
    description="Cognitive Pattern Decoder with Mood & Stress Analysis",
    version="1.0"
)

# --------------------------------------------------
# Enable CORS
# --------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# Request schema
# --------------------------------------------------
class ThoughtRequest(BaseModel):
    text: str

# --------------------------------------------------
# Routes
# --------------------------------------------------
@app.get("/")
def home():
    return {"status": "MindDecode backend is running 🚀"}

@app.post("/analyze")
def analyze_thought(request: ThoughtRequest):
    cleaned_text = clean_text(request.text)
    vector = vectorizer.transform([cleaned_text])

    prediction = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]
    confidence = float(max(probabilities))

    mood = detect_mood(prediction, confidence)
    stress_level = calculate_stress(prediction, confidence)

    return {
        "input_text": request.text,
        "cognitive_pattern": prediction,
        "confidence": round(confidence, 2),
        "mood": mood,
        "stress_level": stress_level
    }
