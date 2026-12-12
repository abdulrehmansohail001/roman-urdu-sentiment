import csv

import numpy as np

from features import add_bigrams, build_vocab, load, vectorize
from logreg import LogisticRegression, binary
from metrics import confusion_matrix
from naive_bayes import NaiveBayes
from normalize import Normalizer


def scores(y_true, y_pred):
    m = confusion_matrix(y_true, y_pred)
    tp = np.diag(m).astype(float)
    p = tp / np.maximum(m.sum(axis=0), 1)
    r = tp / np.maximum(m.sum(axis=1), 1)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return tp.sum() / m.sum(), f1.mean()


texts, y = load("data/train.csv")
test_texts, y_test = load("data/test.csv")

rows = []
acc, f1 = scores(y_test, np.full(len(y_test), np.bincount(y).argmax()))
rows.append(("majority baseline", "-", acc, f1))

settings = [
    ("no normalization", Normalizer(use_dict=False), False, 5000),
    ("dictionary", Normalizer(), False, 5000),
    ("dictionary + edit distance", Normalizer(use_edit=True), False, 5000),
    ("dictionary, 8000 words", Normalizer(), False, 8000),
    ("dictionary + bigrams, 8000 words", Normalizer(), True, 8000),
]

for name, norm, bigrams, size in settings:
    norm.fit(texts)  # learned from training data only
    tok = add_bigrams(norm) if bigrams else norm
    vocab = build_vocab(texts, max_words=size, tok=tok)
    X = vectorize(texts, vocab, tok=tok)
    X_test = vectorize(test_texts, vocab, tok=tok)
    print(f"\n{name}: vocabulary {len(vocab)}, words merged by edit distance {len(norm.edit_map)}")

    nb = NaiveBayes(2.0).fit(X, y)
    rows.append((name, "Naive Bayes", *scores(y_test, nb.predict(X_test))))
    print("  Naive Bayes done")

    lr = LogisticRegression(lr=0.02, epochs=100, l2=1e-4, optimizer="adam").fit(binary(X), y)
    rows.append((name, "Logistic Regression (Adam)", *scores(y_test, lr.predict(binary(X_test)))))
    print("  Logistic Regression done")
    del X, X_test

print(f"\n{'setting':<36}{'model':<28}{'accuracy':>10}{'macro F1':>10}")
for name, model, acc, f1 in rows:
    print(f"{name:<36}{model:<28}{acc:>10.3f}{f1:>10.3f}")

with open("results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["setting", "model", "accuracy", "macro_f1"])
    for name, model, acc, f1 in rows:
        w.writerow([name, model, f"{acc:.4f}", f"{f1:.4f}"])
