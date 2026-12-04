"""Generate the report figures from the trained model and frozen splits.

Run from anywhere:

    python visualizations/make_visualizations.py

Every figure is written as a PNG next to this script. Nothing is trained or
modified; the script only reads ml/data/*.csv, ml/metrics.json,
ml/learning_curve.json and ml/model.joblib.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
ML = ROOT / "ml"
OUT = Path(__file__).resolve().parent

FAKE = "#9d2f2f"
TRUTH = "#2f6b4f"
ACCENT = "#c45a2c"
BLUE = "#3d5a80"
AMBER = "#9a6b12"
INK = "#1c1915"
MUTED = "#6f675d"
PAPER = "#fffaf3"

PALETTE = {"fake": FAKE, "news": TRUTH}
DATASET_LABEL = {
    "fakenewsamt": "FakeNewsAMT",
    "liar": "LIAR",
    "snopes": "Snopes",
}
MAIN_DATASETS = ["fakenewsamt", "liar", "snopes"]

sns.set_theme(
    style="whitegrid",
    context="talk",
    rc={
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "axes.edgecolor": "#d9d0c3",
        "grid.color": "#e7ded1",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.family": "DejaVu Sans",
    },
)


def save(fig: plt.Figure, name: str) -> None:
    path = OUT / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def load_data():
    train = pd.read_csv(ML / "data" / "train.csv")
    test = pd.read_csv(ML / "data" / "test.csv")
    metrics = json.loads((ML / "metrics.json").read_text(encoding="utf-8"))
    curve = json.loads((ML / "learning_curve.json").read_text(encoding="utf-8"))
    pipeline = joblib.load(ML / "model.joblib")
    return train, test, metrics, curve, pipeline


def plot_per_dataset_accuracy(metrics, test):
    accuracy = metrics["per_dataset_accuracy"]
    datasets = [d for d in MAIN_DATASETS if d in accuracy]
    values = [accuracy[d] for d in datasets]
    counts = test["dataset"].value_counts()
    labels = [DATASET_LABEL[d] for d in datasets]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = [FAKE if d == "fakenewsamt" else ACCENT for d in datasets]
    bars = ax.bar(labels, values, color=colors, width=0.6)
    ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=1.5, label="Chance (0.50)")

    for bar, value, dataset in zip(bars, values, datasets):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.03,
            f"{value:.2f}\n(n={int(counts.get(dataset, 0))})",
            ha="center",
            va="bottom",
            fontsize=14,
        )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy by source dataset")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(axis="x", visible=False)
    save(fig, "01_per_dataset_accuracy.png")


def plot_confusion_matrix(metrics):
    matrix = np.array(metrics["confusion_matrix"]["values"])
    labels = [name.capitalize() for name in metrics["labels"]]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap=sns.light_palette(FAKE, as_cmap=True),
        cbar=False,
        square=True,
        linewidths=3,
        linecolor=PAPER,
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"size": 26, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title("Confusion matrix (held-out test set)")
    save(fig, "02_confusion_matrix.png")


def plot_learning_curve(curve):
    frame = pd.DataFrame(curve)
    x = frame["fraction"] * 100
    colors = {"fakenewsamt": FAKE, "liar": BLUE, "snopes": AMBER}

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for dataset in MAIN_DATASETS:
        key = f"acc_{dataset}"
        if key not in frame:
            continue
        mean = frame[key] * 100
        std = frame[f"{key}_std"] * 100
        ax.plot(
            x,
            mean,
            marker="o",
            markersize=7,
            linewidth=2.5,
            color=colors[dataset],
            label=DATASET_LABEL[dataset],
        )
        ax.fill_between(x, mean - std, mean + std, color=colors[dataset], alpha=0.15, linewidth=0)

    ax.axhline(50, color=MUTED, linestyle="--", linewidth=1.4, label="Chance (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v)}%" for v in x])
    ax.set_xlabel("Share of training data used")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Learning curve by dataset (mean ± std, 10 seeds)", pad=12)
    ax.legend(loc="upper left", frameon=False, ncol=2)
    save(fig, "03_learning_curve.png")


def plot_probability_distribution(test, pipeline):
    classes = list(pipeline.named_steps["clf"].classes_)
    fake_index = classes.index("fake")
    probability = pipeline.predict_proba(test["text"].tolist())[:, fake_index]
    frame = pd.DataFrame({"p_fake": probability, "label": test["label"]})

    counts = frame["label"].value_counts()
    tick_labels = [
        f"Fake (n={int(counts.get('fake', 0))})",
        f"News (n={int(counts.get('news', 0))})",
    ]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.stripplot(
        data=frame,
        x="p_fake",
        y="label",
        hue="label",
        order=["fake", "news"],
        palette=PALETTE,
        jitter=0.3,
        size=10,
        alpha=0.85,
        legend=False,
        ax=ax,
    )
    ax.axvline(0.5, color=INK, linestyle="--", linewidth=1.4)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Predicted probability of Fake")
    ax.set_ylabel("")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(tick_labels)
    ax.set_title("Held-out stories: how confidently does the model pick a side?")
    save(fig, "04_probability_distribution.png")


def plot_dataset_composition(train):
    counts = (
        train.groupby(["dataset", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(MAIN_DATASETS)
    )
    labels = [DATASET_LABEL[d] for d in counts.index]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    left = np.zeros(len(counts))
    for label in ["fake", "news"]:
        values = counts[label].to_numpy()
        ax.barh(
            labels,
            values,
            left=left,
            color=PALETTE[label],
            label=label.capitalize(),
            height=0.6,
        )
        for row, (value, offset) in enumerate(zip(values, left)):
            if value:
                ax.text(
                    offset + value / 2,
                    row,
                    str(int(value)),
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold",
                    fontsize=15,
                )
        left += values

    ax.set_xlabel("Training rows")
    ax.set_ylabel("")
    ax.set_title("Training data composition")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        frameon=False,
    )
    ax.grid(axis="y", visible=False)
    save(fig, "05_dataset_composition.png")


def plot_text_lengths(train):
    frame = train.copy()
    frame["chars"] = frame["text"].str.len()

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.boxplot(
        data=frame,
        x="dataset",
        y="chars",
        hue="label",
        order=MAIN_DATASETS,
        hue_order=["fake", "news"],
        palette=PALETTE,
        width=0.6,
        fliersize=0,
        linewidth=1.5,
        ax=ax,
    )
    sns.stripplot(
        data=frame,
        x="dataset",
        y="chars",
        hue="label",
        order=MAIN_DATASETS,
        hue_order=["fake", "news"],
        palette=PALETTE,
        dodge=True,
        jitter=0.18,
        size=3,
        alpha=0.45,
        legend=False,
        ax=ax,
    )
    ax.set_xticks(range(len(MAIN_DATASETS)))
    ax.set_xticklabels([DATASET_LABEL[d] for d in MAIN_DATASETS])
    ax.set_xlabel("")
    ax.set_ylabel("Characters per story")
    ax.set_title("Story length by dataset and label")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], ["Fake", "News"], frameon=False, loc="upper right")
    save(fig, "06_text_length_distribution.png")


def plot_top_features(pipeline):
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["clf"]
    features = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]
    classes = list(classifier.classes_)

    # scikit-learn sorts classes alphabetically: ["fake", "news"].
    # Positive coefficients push toward the second class (news/truth).
    assert classes == ["fake", "news"], classes

    top_n = 12
    order = np.argsort(coefficients)
    selected = np.concatenate([order[:top_n], order[-top_n:]])
    frame = pd.DataFrame(
        {
            "feature": features[selected],
            "weight": coefficients[selected],
        }
    )
    frame["side"] = np.where(frame["weight"] < 0, "Toward Fake", "Toward Truth")
    frame = frame.sort_values("weight")

    fig, ax = plt.subplots(figsize=(9, 10))
    sns.barplot(
        data=frame,
        y="feature",
        x="weight",
        hue="side",
        order=frame["feature"],
        palette={"Toward Fake": FAKE, "Toward Truth": TRUTH},
        dodge=False,
        ax=ax,
    )
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_xlabel("Logistic regression weight")
    ax.set_ylabel("")
    ax.set_title("Strongest learned words and phrases")
    ax.legend(
        title="Pushes toward",
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=2,
    )
    save(fig, "07_top_features.png")


def plot_dataset_label_accuracy(test, pipeline):
    predicted = pipeline.predict(test["text"].tolist())
    frame = test.assign(predicted=predicted, correct=(predicted == test["label"]).astype(int))
    frame = frame[frame["dataset"].isin(MAIN_DATASETS)]

    accuracy = frame.groupby(["dataset", "label"])["correct"].mean().unstack()
    counts = frame.groupby(["dataset", "label"])["correct"].size().unstack()
    accuracy = accuracy.reindex(index=MAIN_DATASETS, columns=["fake", "news"])
    counts = counts.reindex(index=MAIN_DATASETS, columns=["fake", "news"])

    annotations = np.empty(accuracy.shape, dtype=object)
    for row in range(accuracy.shape[0]):
        for column in range(accuracy.shape[1]):
            value = accuracy.iloc[row, column]
            n = counts.iloc[row, column]
            annotations[row, column] = f"{value:.2f}\n(n={int(n)})"

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        accuracy,
        annot=annotations,
        fmt="",
        cmap=sns.light_palette(ACCENT, as_cmap=True),
        vmin=0,
        vmax=1,
        linewidths=3,
        linecolor=PAPER,
        xticklabels=["Fake", "News"],
        yticklabels=[DATASET_LABEL[d] for d in MAIN_DATASETS],
        annot_kws={"size": 15},
        ax=ax,
    )
    ax.set_xlabel("True label")
    ax.set_ylabel("")
    ax.set_title("Accuracy by dataset and label")
    fig.subplots_adjust(left=0.3)
    save(fig, "08_dataset_label_accuracy.png")


def compute_per_dataset_metrics(test, pipeline):
    """Precision, recall and F1 for the positive class ("fake") per dataset."""
    predicted = pipeline.predict(test["text"].tolist())
    frame = test.assign(predicted=predicted)
    frame = frame[frame["dataset"].isin(MAIN_DATASETS)]

    rows = []
    for dataset in MAIN_DATASETS:
        subset = frame[frame["dataset"] == dataset]
        truth = subset["label"]
        guess = subset["predicted"]
        rows.append(
            {
                "dataset": dataset,
                "precision": precision_score(truth, guess, pos_label="fake", zero_division=0),
                "recall": recall_score(truth, guess, pos_label="fake", zero_division=0),
                "accuracy": float((truth == guess).mean()),
                "f1": f1_score(truth, guess, pos_label="fake", zero_division=0),
                "n": len(subset),
            }
        )
    return pd.DataFrame(rows)


def plot_metric_by_dataset(frame, metric, title, color, filename):
    labels = [DATASET_LABEL[d] for d in frame["dataset"]]
    values = frame[metric].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars = ax.bar(labels, values, color=color, width=0.6)
    for bar, value, n in zip(bars, values, frame["n"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.03,
            f"{value:.2f}\n(n={int(n)})",
            ha="center",
            va="bottom",
            fontsize=14,
        )

    ax.set_ylim(0, 1.25)
    ax.set_xlabel("Type of dataset")
    ax.set_ylabel(metric.replace("f1", "F1").capitalize())
    ax.set_title(f"{title} by dataset (positive class: fake)")
    ax.grid(axis="x", visible=False)
    save(fig, filename)


def plot_grouped_metrics(frame, overall_f1=None, overall_accuracy=None):
    long = frame.melt(
        id_vars=["dataset", "n"],
        value_vars=["precision", "recall", "accuracy", "f1"],
        var_name="metric",
        value_name="score",
    )
    long["metric"] = long["metric"].map(
        {
            "precision": "Precision",
            "recall": "Recall",
            "accuracy": "Accuracy",
            "f1": "F1",
        }
    )
    long["dataset"] = long["dataset"].map(DATASET_LABEL)
    order = [DATASET_LABEL[d] for d in MAIN_DATASETS]
    hue_order = ["Precision", "Recall", "Accuracy", "F1"]
    palette = {
        "Precision": BLUE,
        "Recall": ACCENT,
        "Accuracy": AMBER,
        "F1": TRUTH,
    }

    fig, ax = plt.subplots(figsize=(11.5, 6))
    sns.barplot(
        data=long,
        x="dataset",
        y="score",
        hue="metric",
        order=order,
        hue_order=hue_order,
        palette=palette,
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=2, fontsize=9.5)

    ax.set_ylim(0, 1.18)
    ax.set_xlabel("Type of dataset")
    ax.set_ylabel("Score")
    ax.set_title("Precision, recall, accuracy and F1 by dataset")

    summary = []
    if overall_accuracy is not None:
        summary.append(f"Overall accuracy: {overall_accuracy:.2f}")
    if overall_f1 is not None:
        summary.append(f"Overall F1 (fake): {overall_f1:.2f}")
    if summary:
        ax.text(
            0.02,
            0.96,
            "\n".join(summary),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=12,
            color=MUTED,
        )

    ax.legend(
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.26),
    )
    ax.grid(axis="x", visible=False)
    save(fig, "13_metrics_by_dataset.png")


def plot_overall_metrics_pie(overall):
    metrics = [
        ("Precision", overall["precision"], BLUE),
        ("Recall", overall["recall"], ACCENT),
        ("Accuracy", overall["accuracy"], AMBER),
        ("F1", overall["f1"], TRUTH),
    ]
    values = [value for _, value, _ in metrics]
    colors = [color for _, _, color in metrics]
    labels = [f"{name}\n{value:.2f}" for name, value, _ in metrics]

    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.pie(
        values,
        labels=labels,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.42, "edgecolor": PAPER, "linewidth": 3},
        textprops={"fontsize": 15, "color": INK},
    )
    ax.text(
        0,
        0,
        "30\ntest data",
        ha="center",
        va="center",
        fontsize=14,
        color=MUTED,
        linespacing=1.4,
    )
    ax.set_title("Overall evaluation metrics", pad=20)
    fig.text(
        0.5,
        0.02,
        "Slice size is relative; the four scores are not parts of one whole.",
        ha="center",
        fontsize=11,
        color=MUTED,
    )
    save(fig, "14_overall_metrics_pie.png")


def plot_class_balance(train, test):
    train_counts = train["label"].value_counts().reindex(["fake", "news"]).fillna(0)
    test_counts = test["label"].value_counts().reindex(["fake", "news"]).fillna(0)
    frame = pd.DataFrame(
        {
            "Split": ["Train", "Train", "Test", "Test"],
            "Label": ["Fake", "News", "Fake", "News"],
            "Rows": [
                train_counts["fake"],
                train_counts["news"],
                test_counts["fake"],
                test_counts["news"],
            ],
        }
    )
    frame["Label"] = pd.Categorical(frame["Label"], ["Fake", "News"])

    fig, ax = plt.subplots(figsize=(7.5, 5))
    sns.barplot(
        data=frame,
        x="Split",
        y="Rows",
        hue="Label",
        palette={"Fake": FAKE, "News": TRUTH},
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, padding=3, fontsize=14)
    ax.set_ylim(0, frame["Rows"].max() * 1.18)
    ax.set_xlabel("")
    ax.set_ylabel("Rows")
    ax.set_title("Class balance in the frozen splits")
    ax.legend(frameon=False)
    save(fig, "09_class_balance.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, test, metrics, curve, pipeline = load_data()

    plot_per_dataset_accuracy(metrics, test)
    plot_confusion_matrix(metrics)
    plot_learning_curve(curve)
    plot_probability_distribution(test, pipeline)
    plot_dataset_composition(train)
    plot_text_lengths(train)
    plot_top_features(pipeline)
    plot_dataset_label_accuracy(test, pipeline)

    per_dataset = compute_per_dataset_metrics(test, pipeline)
    plot_metric_by_dataset(
        per_dataset, "precision", "Precision", BLUE, "10_precision_by_dataset.png"
    )
    plot_metric_by_dataset(
        per_dataset, "recall", "Recall", ACCENT, "11_recall_by_dataset.png"
    )
    plot_metric_by_dataset(
        per_dataset, "f1", "F1 score", TRUTH, "12_f1_by_dataset.png"
    )
    live_predictions = pipeline.predict(test["text"].tolist())
    overall = {
        "precision": precision_score(
            test["label"], live_predictions, pos_label="fake", zero_division=0
        ),
        "recall": recall_score(
            test["label"], live_predictions, pos_label="fake", zero_division=0
        ),
        "accuracy": float((test["label"].to_numpy() == live_predictions).mean()),
        "f1": f1_score(test["label"], live_predictions, pos_label="fake", zero_division=0),
    }
    plot_grouped_metrics(per_dataset, overall["f1"], overall["accuracy"])
    plot_overall_metrics_pie(overall)

    plot_class_balance(train, test)

    print(f"\nDone. Figures written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
