# =====================
# IMPORTS
# =====================
from fastapi import FastAPI, UploadFile, File
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image, ImageFile
import io
import json
import re
import google.generativeai as genai
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# =====================
# FIX IMAGE ISSUES
# =====================
ImageFile.LOAD_TRUNCATED_IMAGES = True

# =====================
# APP INIT
# =====================
app = FastAPI(title="Civic Sarthi AI API")

# =====================
# GEMINI CONFIG
# =====================
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# =====================
# MODEL PATH
# =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "waste_classifier_finetuned.keras")

# =====================
# LOAD MODEL LAZY
# =====================
model = None

def get_model():
    global model
    if model is None:
        print("Loading model...")
        model = load_model(MODEL_PATH)
        print("Model loaded successfully")
    return model

# =====================
# CLASSES
# =====================
classes = ['cardboard', 'glass', 'hazardous', 'metal', 'paper', 'plastic', 'trash']

CATEGORY_MAP = {
    "plastic": "Recyclable",
    "paper": "Recyclable",
    "cardboard": "Recyclable",
    "glass": "Recyclable",
    "metal": "Recyclable",
    "hazardous": "Hazardous",
    "trash": "General Waste"
}

# =====================
# PREPROCESS IMAGE
# =====================
def preprocess_image(img):
    try:
        img = img.resize((224, 224))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except:
        return None

# =====================
# PREDICTION
# =====================
def predict_image(img):
    try:
        model = get_model()
        img_array = preprocess_image(img)

        if img_array is None:
            return "invalid", 0.0

        preds = model.predict(img_array, verbose=0)[0]
        class_index = np.argmax(preds)
        confidence = float(np.max(preds))

        return classes[class_index], confidence

    except Exception as e:
        print("Prediction error:", e)
        return "error", 0.0

# =====================
# CLEAN JSON
# =====================
def extract_json(text):
    match = re.search(r'\{.*\}', text, re.DOTALL)
    return match.group() if match else "{}"

# =====================
# FALLBACK DATA
# =====================
def fallback_llm(label):
    return {
        "importance": f"{label} plays an important role in waste management.",
        "innovations": ["Eco-friendly materials", "Smart recycling", "Reduced waste packaging"],
        "facts": ["Widely used", "Recyclable", "Common waste type"],
        "why_it_matters": "Proper disposal reduces environmental impact.",

        "guidance": {
            "reusable": {
                "possible": True,
                "ideas": [
                    f"Reuse {label} in DIY crafts",
                    f"Use {label} for storage",
                    f"Repurpose {label} creatively",
                    f"Use {label} for packaging"
                ]
            },
            "recyclable": {
                "possible": True,
                "methods": [
                    "Send to recycling center",
                    "Separate from wet waste",
                    "Clean before disposal",
                    "Use local recycling programs"
                ]
            },
            "disposable": {
                "type": "external",
                "home_disposal": "Dispose in dry waste bin",
                "external_options": [
                    "Municipal collection",
                    "Nearby recycling center",
                    "Scrap dealer",
                    "NGO collection drive"
                ]
            }
        }
    }

# =====================
# FIX EMPTY FIELDS
# =====================
def fix_output(data, label):

    g = data.get("guidance", {})

    if not g.get("reusable", {}).get("ideas"):
        g["reusable"] = {
            "possible": True,
            "ideas": [
                f"Reuse {label} in DIY",
                f"Storage use",
                f"Craft making",
                f"Packaging reuse"
            ]
        }

    if not g.get("recyclable", {}).get("methods"):
        g["recyclable"] = {
            "possible": True,
            "methods": [
                "Send to recycling center",
                "Clean before recycling",
                "Separate dry waste",
                "Use scrap dealers"
            ]
        }

    if not g.get("disposable", {}).get("external_options"):
        g["disposable"] = {
            "type": "external",
            "home_disposal": "Dispose in dry waste bin",
            "external_options": [
                "Municipal collection",
                "Recycling center",
                "NGO drive",
                "Waste pickup service"
            ]
        }

    data["guidance"] = g
    return data

# =====================
# GEMINI LLM
# =====================
def generate_llm_response(label, category):

    prompt = f"""
    Waste Type: {label}
    Category: {category}

    Give structured JSON:

    importance: 2 lines
    innovations: 3 points
    facts: 3 points
    why_it_matters: 2 lines

    guidance:
    reusable (3-4 ideas)
    recyclable (3-4 methods)
    disposable (real options)

    Only JSON.
    """

    try:
        model_gemini = genai.GenerativeModel("gemini-1.5-flash")
        response = model_gemini.generate_content(prompt)

        text = response.text
        clean = extract_json(text)

        data = json.loads(clean)
        return fix_output(data, label)

    except Exception as e:
        print("LLM error:", e)
        return fallback_llm(label)

# =====================
# ROUTES
# =====================
@app.get("/")
def home():
    return {"message": "Civic Sarthi AI API running 🚀"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")

        label, confidence = predict_image(img)
        category = CATEGORY_MAP.get(label, "Unknown")

        if confidence < 0.6:
            category = "Uncertain / Mixed Waste"

        llm_data = generate_llm_response(label, category)

        return {
            "prediction": label,
            "category": category,
            "confidence": round(confidence, 3),

            "report": {
                "importance": llm_data["importance"],
                "innovations": llm_data["innovations"],
                "facts": llm_data["facts"],
                "why_it_matters": llm_data["why_it_matters"]
            },

            "guidance": llm_data["guidance"],

            "summary": f"{label} waste detected. Smart guidance and sustainability insights generated."
        }

    except Exception as e:
        return {"error": str(e)}