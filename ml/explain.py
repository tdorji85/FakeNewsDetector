"""Per-word explanation of a TF-IDF + logistic regression prediction.

Each term's contribution = its TF-IDF value in the text x the model's weight.
Negative pushes toward "fake", positive toward "news" (truth). Two-word
phrases split their contribution equally between both words.

Used by ml/api.py (word highlighting on the Check a story page) and code.py.
"""

import re


def word_segments(pipeline, text):
    """Split text into segments [{"text": str, "score": float}] covering the
    whole input (spaces and punctuation included, with score 0)."""
    vectorizer = pipeline.named_steps["tfidf"]
    weights = pipeline.named_steps["clf"].coef_[0]
    names = vectorizer.get_feature_names_out()
    row = vectorizer.transform([text])

    per_word = {}
    for index, value in zip(row.indices, row.data):
        term = names[index]
        parts = term.split(" ")
        share = value * weights[index] / len(parts)
        for word in parts:
            per_word[word] = per_word.get(word, 0.0) + share

    # Same token rule as TfidfVectorizer's default token_pattern.
    pattern = re.compile(vectorizer.token_pattern)
    segments, last = [], 0
    for match in pattern.finditer(text):
        if match.start() > last:
            segments.append({"text": text[last:match.start()], "score": 0.0})
        word = match.group(0)
        segments.append({"text": word, "score": float(per_word.get(word.lower(), 0.0))})
        last = match.end()
    if last < len(text):
        segments.append({"text": text[last:], "score": 0.0})
    return segments
