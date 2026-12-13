import csv
from collections import Counter

import numpy as np

from clean import tokenize

LABELS = ["Negative", "Neutral", "Positive"]


def add_bigrams(tok):
    """Wrap a tokenizer so it also returns word pairs like 'baat_nhi'."""
    def wrapped(text):
        words = tok(text)
        return words + [a + "_" + b for a, b in zip(words, words[1:])]
    return wrapped


def add_char_ngrams(tok, n=3):
    """Wrap a tokenizer so it also returns letter groups, e.g. '#ach' for acha."""
    def wrapped(text):
        words = tok(text)
        grams = []
        for w in words:
            padded = f"<{w}>"
            grams += ["#" + padded[i:i + n] for i in range(len(padded) - n + 1)]
        return words + grams
    return wrapped


NEGATE_BEFORE = {"nahi"}       # "acha nahi": the negator comes after the word
NEGATE_AFTER = {"na", "mat"}   # "mat karo": the negator comes before the word


def add_negation(tok):
    """Wrap a tokenizer so words near a negator become 'not_<word>'."""
    def wrapped(text):
        words = tok(text)
        out = list(words)
        for i, w in enumerate(words):
            if w in NEGATE_BEFORE:
                for j in range(max(0, i - 2), i):
                    out[j] = "not_" + words[j]
            elif w in NEGATE_AFTER:
                for j in range(i + 1, min(len(words), i + 3)):
                    out[j] = "not_" + words[j]
        return out
    return wrapped


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    texts = [r[0] for r in rows]
    y = np.array([LABELS.index(r[1]) for r in rows])
    return texts, y


def build_vocab(texts, max_words=5000, min_count=2, tok=tokenize):
    counts = Counter(w for t in texts for w in tok(t))
    common = [w for w, c in counts.most_common(max_words) if c >= min_count]
    return {w: i for i, w in enumerate(common)}


def vectorize(texts, vocab, tok=tokenize):
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for row, t in enumerate(texts):
        for w in tok(t):
            if w in vocab:
                X[row, vocab[w]] += 1
    return X


if __name__ == "__main__":
    texts, y = load("data/train.csv")
    vocab = build_vocab(texts)
    X = vectorize(texts, vocab)
    words = list(vocab)
    print("vocabulary size:", len(vocab))
    print("matrix shape:", X.shape)
    print("first 15 words:", words[:15])
    print("comment:", texts[1])
    print("label:", LABELS[y[1]])
    print("non-zero counts:", {words[i]: int(X[1, i]) for i in np.nonzero(X[1])[0]})
