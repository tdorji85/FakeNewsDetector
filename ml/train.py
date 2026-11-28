"""Train a binary TF-IDF + logistic regression classifier.

Labels are only "fake" and "news". The fitted vectorizer and model are
saved together so the API uses the same preprocessing as training.
"""

import csv
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MODEL_PATH = HERE / "model.joblib"
REPORT_PATH = HERE / "metrics.json"


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    texts = [row["text"] for row in rows]
    labels = [row["label"] for row in rows]
    datasets = [row["dataset"] for row in rows]
    return texts, labels, datasets


def build_pipeline():
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.9,
                ),
            ),
            (
                "clf",
                LogisticRegression(max_iter=1000, solver="liblinear"),
            ),
        ]
    )


def main():
    train_text, train_labels, _ = load_csv(DATA / "train.csv")
    test_text, test_labels, test_datasets = load_csv(DATA / "test.csv")

    pipeline = build_pipeline()
    pipeline.fit(train_text, train_labels)

    predicted = pipeline.predict(test_text)
    labels = ["fake", "news"]
    matrix = confusion_matrix(test_labels, predicted, labels=labels)
    report = classification_report(test_labels, predicted, labels=labels, output_dict=True, zero_division=0)
    metrics = {
        "train_rows": len(train_text),
        "test_rows": len(test_text),
        "accuracy": accuracy_score(test_labels, predicted),
        "labels": labels,
        "confusion_matrix": {
            "rows": labels,
            "columns": labels,
            "values": matrix.tolist(),
        },
        "per_class": {
            label: {
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1": report[label]["f1-score"],
                "support": report[label]["support"],
            }
            for label in labels
        },
        "per_dataset_accuracy": {
            name: accuracy_score(
                [t for t, d in zip(test_labels, test_datasets) if d == name],
                [p for p, d in zip(predicted, test_datasets) if d == name],
            )
            for name in sorted(set(test_datasets))
        },
    }

    joblib.dump(pipeline, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Trained on {len(train_text)} rows, tested on {len(test_text)} rows\n")
    print(f"Accuracy: {metrics['accuracy']:.3f}\n")
    print("Classification report (test set):")
    print(classification_report(test_labels, predicted, labels=labels, zero_division=0))
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(f"{'':>8}{'fake':>8}{'news':>8}")
    for name, row in zip(labels, matrix):
        print(f"{name:>8}{row[0]:>8}{row[1]:>8}")
    print("\nAccuracy per dataset:")
    for name, value in metrics["per_dataset_accuracy"].items():
        print(f"  {name:<12}{value:.3f}")
    print()
    print(f"Saved {MODEL_PATH}")
    print(f"Saved {REPORT_PATH}")


if __name__ == "__main__":
    main()
