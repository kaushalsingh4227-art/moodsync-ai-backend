import cv2
import base64
import numpy as np
import tensorflow as tf
import json
import openai
from flask import Flask, request, jsonify
from flask_cors import CORS

# ---------------- CONFIG ----------------
openai.api_key = "YOUR_OPENAI_API_KEY"

MODEL_PATH = "emotion_model.keras"
CLASS_INDEX_PATH = "class_indices.json"

# ---------------- LOAD MODEL ----------------
model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_INDEX_PATH) as f:
    class_indices = json.load(f)

index_to_label = {v: k for k, v in class_indices.items()}

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------------- FLASK APP ----------------
app = Flask(__name__)
CORS(app)

# ---------------- GENAI REASONING ----------------
def generate_ai_reason(emotion, confidence):
    prompt = f"""
You are an AI emotion analysis assistant.

Detected emotion: {emotion}
Confidence: {confidence}

Explain in simple human language:
1. Why this emotion might be detected from facial expressions
2. Why this type of music is suitable for this emotion
Limit response to 3–4 lines.
"""

    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )

    return response.choices[0].message["content"]

# ---------------- EMOTION DETECTION ----------------
@app.route("/detect-emotion", methods=["POST"])
def detect_emotion():
    try:
        data = request.json["image"]
        image_data = base64.b64decode(data.split(",")[1])

        np_arr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            return jsonify({"error": "No face detected"})

        x, y, w, h = faces[0]
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))
        face = face / 255.0
        face = np.reshape(face, (1, 48, 48, 1))

        preds = model.predict(face)
        confidence = float(np.max(preds))
        label = index_to_label[np.argmax(preds)]

        # ---- GenAI Reasoning ----
        ai_reason = generate_ai_reason(label, confidence)

        # ---- Dummy Music (replace with Spotify API) ----
        songs = [
            {"name": "Sample Track", "artist": "MoodSync AI"}
        ]

        return jsonify({
            "emotion": label,
            "confidence": confidence,
            "songs": songs,
            "ai_reason": ai_reason
        })

    except Exception as e:
        return jsonify({"error": str(e)})

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)
