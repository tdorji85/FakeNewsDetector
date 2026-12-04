# Visualizations

Figures for the FakeNewsDetector report, generated with seaborn from the
frozen splits, metrics and trained model. No model is trained or modified
here.

## Regenerate

```bash
python visualizations/make_visualizations.py
```

Requires `seaborn`, `pandas`, `matplotlib`, `scikit-learn` and `joblib`
(see `ml/requirements.txt`). Each run overwrites the PNGs in this folder.

## Figures

| File | What it shows |
|---|---|
| `01_per_dataset_accuracy.png` | Test accuracy for FakeNewsAMT (0.30, n=8), LIAR (0.80, n=10) and Snopes (0.40, n=10), against a 0.50 chance line. |
| `02_confusion_matrix.png` | 2x2 confusion matrix from `ml/metrics.json`: 5 TP, 10 FN, 5 FP, 10 TN. |
| `03_learning_curve.png` | Accuracy at 25/50/75/100% of training data, mean ± std over 10 seeds. FakeNewsAMT stays flat. |
| `04_probability_distribution.png` | Predicted P(fake) for each held-out story, split by true label. Most points cluster around 0.5, showing the classes barely separate. |
| `05_dataset_composition.png` | Training rows per dataset and label: 20+20, 20+20, 20+19. |
| `06_text_length_distribution.png` | Character length by dataset and label. FakeNewsAMT stories are much longer than LIAR/Snopes claims, a possible confound. |
| `07_top_features.png` | The 12 strongest negative and positive logistic-regression weights, i.e. words/phrases pushing toward Fake or Truth. |
| `08_dataset_label_accuracy.png` | Accuracy broken down by dataset and true label, annotated with cell size. The `mixed` test row is excluded. |
| `09_class_balance.png` | Fake vs news counts in the train and test splits. |
| `10_precision_by_dataset.png` | Precision for the fake class per dataset, with sample sizes. |
| `11_recall_by_dataset.png` | Recall for the fake class per dataset, with sample sizes. |
| `12_f1_by_dataset.png` | F1 for the fake class per dataset, with sample sizes. |
| `13_metrics_by_dataset.png` | Grouped bars combining precision, recall, accuracy and F1 per dataset, plus overall accuracy (0.48) and fake-class F1 (0.44) as annotations. |
| `14_overall_metrics_pie.png` | Overall precision (0.55), recall (0.38), accuracy (0.48) and F1 (0.44) as a donut. Slice size is relative; the scores are not parts of one whole. |

Figures 10–13 use the positive class `fake` for precision, recall and F1;
figure 13 also reports overall accuracy. Change `pos_label` in
`compute_per_dataset_metrics()` to report the `news` class instead.

## Notes

- The test set is small (29 rows; 8 for FakeNewsAMT), so per-dataset and
  per-cell figures are noisy by nature. Sample sizes are printed on the
  figures where relevant.
- `08` excludes the single `mixed` test row because an n=1 cell would read
  as either 0.00 or 1.00.
- `metrics.json` reports 120/30 rows while the committed CSVs hold 119/29.
  Figures 08 and 10–13 are computed live by running `model.joblib` on the
  committed `test.csv`, while 01–02 read `metrics.json`. That is why 01 shows
  FakeNewsAMT accuracy 0.30 but 12 shows F1 0.00 for the same dataset: the JSON
  comes from an older 30-row split. Regenerating `metrics.json` against the
  current split would make the whole folder consistent.
