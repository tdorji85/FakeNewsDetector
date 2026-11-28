"""Measure how test performance changes with the amount of training data.

Trains the same TF-IDF + logistic regression pipeline as train.py on 25%,
50%, 75% and 100% of data/train.csv and evaluates each on the full, fixed
data/test.csv. Subsets are stratified by (dataset, label) so every fraction
keeps the same balance of fake/news across fakenewsamt, liar and snopes.

Because the training set is small, each fraction below 100% is repeated with
several random seeds and the mean and standard deviation are reported.
Does not touch model.joblib or metrics.json.
"""

import json
import random
import statistics
from collections import defaultdict

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from train import DATA, HERE, build_pipeline, load_csv

FRACTIONS = [0.25, 0.50, 0.75, 1.00]
SEEDS = list(range(10))
REPORT_PATH = HERE / "learning_curve.json"


def stratified_subset(rows, fraction, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[(row[2], row[1])].append(row)  # (dataset, label)
    subset = []
    for key in sorted(groups):
        members = groups[key]
        subset.extend(rng.sample(members, round(len(members) * fraction)))
    return subset


def evaluate(train_rows, test_text, test_labels, test_datasets):
    pipeline = build_pipeline()
    pipeline.fit([r[0] for r in train_rows], [r[1] for r in train_rows])
    predicted = pipeline.predict(test_text)
    result = {
        "accuracy": accuracy_score(test_labels, predicted),
        "macro_f1": f1_score(test_labels, predicted, average="macro", zero_division=0),
        "fake_precision": precision_score(test_labels, predicted, pos_label="fake", zero_division=0),
        "fake_recall": recall_score(test_labels, predicted, pos_label="fake", zero_division=0),
    }
    for name in sorted(set(test_datasets)):
        idx = [i for i, d in enumerate(test_datasets) if d == name]
        result[f"acc_{name}"] = accuracy_score([test_labels[i] for i in idx], [predicted[i] for i in idx])
    return result


def main():
    train_rows = list(zip(*load_csv(DATA / "train.csv")))
    test_text, test_labels, test_datasets = load_csv(DATA / "test.csv")

    results = []
    for fraction in FRACTIONS:
        seeds = SEEDS if fraction < 1.0 else [0]  # 100% is deterministic
        runs = []
        for seed in seeds:
            subset = stratified_subset(train_rows, fraction, random.Random(seed))
            runs.append(evaluate(subset, test_text, test_labels, test_datasets))
        summary = {"fraction": fraction, "train_rows": len(subset), "runs": len(runs)}
        for metric in runs[0]:
            values = [r[metric] for r in runs]
            summary[metric] = statistics.mean(values)
            summary[f"{metric}_std"] = statistics.pstdev(values)
        results.append(summary)

    REPORT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    names = sorted(set(test_datasets))
    print(f"Test set: {len(test_text)} rows (fixed). Means over {len(SEEDS)} seeds for <100%.\n")
    header = f"{'Data':>5} {'Rows':>5}  {'Accuracy':>15}  {'Macro F1':>15}  {'Fake P':>6} {'Fake R':>6}  " + " ".join(f"{n:>11}" for n in names)
    print(header)
    print("-" * len(header))
    for s in results:
        acc = f"{s['accuracy']:.3f} +- {s['accuracy_std']:.3f}"
        f1 = f"{s['macro_f1']:.3f} +- {s['macro_f1_std']:.3f}"
        per = " ".join(f"{s[f'acc_{n}']:>11.3f}" for n in names)
        print(f"{s['fraction']:>5.0%} {s['train_rows']:>5}  {acc:>15}  {f1:>15}  {s['fake_precision']:>6.3f} {s['fake_recall']:>6.3f}  {per}")
    print(f"\nSaved {REPORT_PATH}")


if __name__ == "__main__":
    main()
