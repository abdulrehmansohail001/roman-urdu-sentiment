import csv

import numpy as np

from features import build_vocab, load, vectorize
from logreg import LogisticRegression
from metrics import confusion_matrix
from normalize import Normalizer


def scores(y_true, y_pred):
    m = confusion_matrix(y_true, y_pred)
    tp = np.diag(m).astype(float)
    p = tp / np.maximum(m.sum(axis=0), 1)
    r = tp / np.maximum(m.sum(axis=1), 1)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return tp.sum() / m.sum(), f1.mean(), r[0]


texts, y = load("data/train.csv")
test_texts, y_test = load("data/test.csv")

norm = Normalizer()
vocab = build_vocab(texts, max_words=8000, tok=norm)
X = np.minimum(vectorize(texts, vocab, tok=norm), 1)
X_test = np.minimum(vectorize(test_texts, vocab, tok=norm), 1)

rows = []
for name, cw in [("normal loss", None), ("balanced classes", "balanced")]:
    lr = LogisticRegression(lr=0.02, epochs=100, l2=1e-4, optimizer="adam", class_weight=cw).fit(X, y)
    rows.append((name, *scores(y_test, lr.predict(X_test))))
    print(f"  {name} done")

print(f"\n{'setting':<22}{'accuracy':>10}{'macro F1':>10}{'Negative recall':>17}")
for name, acc, f1, rec in rows:
    print(f"{name:<22}{acc:>10.3f}{f1:>10.3f}{rec:>17.3f}")

with open("results_balanced.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["setting", "accuracy", "macro_f1", "negative_recall"])
    for name, acc, f1, rec in rows:
        w.writerow([name, f"{acc:.4f}", f"{f1:.4f}", f"{rec:.4f}"])
