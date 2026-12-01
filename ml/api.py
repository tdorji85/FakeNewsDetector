"""Serve the trained classifier for the Check a story page."""

import json
from pathlib import Path

import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

from explain import word_segments

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "model.joblib"

app = Flask(__name__)
CORS(app)
pipeline = joblib.load(MODEL_PATH)
classes = list(pipeline.named_steps["clf"].classes_)

metrics = json.loads((HERE / "metrics.json").read_text(encoding="utf-8"))
NOTE = (
    f"TF-IDF + Logistic Regression trained on {metrics['train_rows']} labeled stories "
    f"(40 each from fakenewsamt, LIAR and Snopes); it scored "
    f"{metrics['accuracy']:.0%} accuracy on {metrics['test_rows']} held-out test stories."
)


def explain(text, label):
    if label == "news":
        return {
            "headline": "This story is classified as truth.",
            "language": "Closer to the truthful examples",
            "source": "Judged from the wording only",
            "caution": "Still compare it with a trusted outlet.",
            "note": NOTE,
        }
    return {
        "headline": "This story is classified as fake.",
        "language": "Closer to the fake examples",
        "source": "Judged from the wording only",
        "caution": "Do not share it yet.",
        "note": NOTE,
    }


@app.get("/health")
def health():
    return jsonify({"ok": True, "labels": classes})


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text") or "").strip()
    if len(text) < 30:
        return jsonify({"error": "Paste a longer story before checking it."}), 400

    probabilities = pipeline.predict_proba([text])[0]
    scored = {name: float(value) for name, value in zip(classes, probabilities)}
    label = max(scored, key=scored.get)
    fake_percent = round(scored["fake"] * 100)
    truth_percent = 100 - fake_percent  # keep the two halves summing to exactly 100
    score = fake_percent if label == "fake" else truth_percent
    return jsonify(
        {
            "label": label,
            "tone": label,
            "score": score,
            "fake_percent": fake_percent,
            "truth_percent": truth_percent,
            "words": word_segments(pipeline, text),
            **explain(text, label),
        }
    )


if __name__ == "__main__":
    app.run(port=5000)
