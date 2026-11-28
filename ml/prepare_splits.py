"""Sample a balanced fake/news split from the three local datasets.

Each dataset contributes 40 training rows and 10 test rows:
20 fake + 20 news for training, and 5 fake + 5 news for testing.
"""

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "data"
SEED = 42
TRAIN_PER_CLASS = 20
TEST_PER_CLASS = 5

LIAR_FAKE = {"false", "barely-true", "pants-fire"}
LIAR_NEWS = {"true", "mostly-true", "half-true"}
SNOPES_FAKE = {"false"}
SNOPES_NEWS = {"true"}


def read_text(path):
    return path.read_text(encoding="utf-8", errors="replace").strip()


def sample_pair(fake_rows, news_rows, rng):
    need = TRAIN_PER_CLASS + TEST_PER_CLASS
    if len(fake_rows) < need or len(news_rows) < need:
        raise RuntimeError(f"Not enough labeled rows: {len(fake_rows)} fake, {len(news_rows)} news")
    fake = rng.sample(fake_rows, need)
    news = rng.sample(news_rows, need)
    train = fake[:TRAIN_PER_CLASS] + news[:TRAIN_PER_CLASS]
    test = fake[TRAIN_PER_CLASS:] + news[TRAIN_PER_CLASS:]
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def from_folders(dataset, folder):
    rows = []
    for label, dirname in (("fake", "fake"), ("news", "legit")):
        for path in sorted((folder / dirname).glob("*.txt")):
            text = read_text(path)
            if text:
                rows.append({"text": text, "label": label, "dataset": dataset, "source": path.name})
    return [row for row in rows if row["label"] == "fake"], [row for row in rows if row["label"] == "news"]


def from_liar():
    fake, news = [], []
    for split in ("train.tsv", "valid.tsv", "test.tsv"):
        for line in (ROOT / "src" / "liar_dataset" / split).read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            rating, statement = parts[1].strip().lower(), parts[2].strip()
            if not statement:
                continue
            row = {"text": statement, "dataset": "liar", "source": parts[0]}
            if rating in LIAR_FAKE:
                fake.append({**row, "label": "fake"})
            elif rating in LIAR_NEWS:
                news.append({**row, "label": "news"})
    return fake, news


def from_snopes():
    fake, news = [], []
    with (ROOT / "datasets" / "snopes" / "snopeswithsum.csv").open(encoding="utf-8", errors="replace", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle), start=2):
            claim = (row.get("claim") or "").strip()
            rating = (row.get("rate") or "").strip().lower()
            if not claim:
                continue
            item = {"text": claim, "dataset": "snopes", "source": f"row-{index}"}
            if rating in SNOPES_FAKE:
                fake.append({**item, "label": "fake"})
            elif rating in SNOPES_NEWS:
                news.append({**item, "label": "news"})
    return fake, news


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label", "dataset", "source"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    rng = random.Random(SEED)
    sources = {
        "fakenewsamt": from_folders("fakenewsamt", ROOT / "fakenewsamt" / "training" / "training" / "fakeNewsDataset"),
        "liar": from_liar(),
        "snopes": from_snopes(),
    }

    train, test = [], []
    print("Available labeled rows")
    for name, (fake, news) in sources.items():
        print(f"  {name}: {len(fake)} fake, {len(news)} news")
        part_train, part_test = sample_pair(fake, news, rng)
        train.extend(part_train)
        test.extend(part_test)

    rng.shuffle(train)
    rng.shuffle(test)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "train.csv", train)
    write_csv(OUT / "test.csv", test)

    def counts(rows):
        labels = {}
        datasets = {}
        for row in rows:
            labels[row["label"]] = labels.get(row["label"], 0) + 1
            datasets[row["dataset"]] = datasets.get(row["dataset"], 0) + 1
        return labels, datasets

    print(f"\nTrain: {len(train)} rows {counts(train)}")
    print(f"Test:  {len(test)} rows {counts(test)}")
    print(f"Wrote {OUT / 'train.csv'}")
    print(f"Wrote {OUT / 'test.csv'}")


if __name__ == "__main__":
    main()
