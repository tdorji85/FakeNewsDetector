"""Try the trained model on your own stories from the terminal.

Usage:
    python predict.py "Paste a headline or story here"
    python predict.py            (then type stories one per line; empty line quits)
"""

import sys
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
pipeline = joblib.load(MODEL_PATH)
classes = list(pipeline.named_steps["clf"].classes_)


def check(text):
    probabilities = pipeline.predict_proba([text])[0]
    scores = dict(zip(classes, probabilities))
    label = max(scores, key=scores.get)
    print(f"  -> {label.upper()}  (fake {scores['fake']:.0%}, news {scores['news']:.0%})")


if len(sys.argv) > 1:
    check(" ".join(sys.argv[1:]))
else:
    print("Type a story and press Enter (empty line to quit).")
    while True:
        text = input("> ").strip()
        if not text:
            break
        check(text)
