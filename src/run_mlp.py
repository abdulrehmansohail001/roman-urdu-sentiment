import csv

import numpy as np

from features import build_vocab, load, vectorize
from logreg import LogisticRegression, softmax
from metrics import confusion_matrix
from mlp import MLP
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

# same training part for every model; the last 15% is used to pick the best epoch
cut = int(0.85 * len(texts))
X_fit, y_fit, X_val, y_val = X[:cut], y[:cut], X[cut:], y[cut:]

rows = []
lr = LogisticRegression(lr=0.02, epochs=100, l2=1e-4, optimizer="adam",
                        class_weight="balanced").fit(X_fit, y_fit)
rows.append(("Logistic Regression", *scores(y_test, lr.predict(X_test))))
print("  Logistic Regression done")

mlps = []
for seed in (0, 1, 2):
    mlp = MLP(seed=seed, class_weight="balanced").fit(X_fit, y_fit, X_val, y_val, verbose=(seed == 0))
    mlps.append(mlp)
    rows.append((f"MLP (64 hidden), seed {seed}, best epoch {mlp.best_epoch}",
                 *scores(y_test, mlp.predict(X_test))))
    print(f"  MLP seed {seed} done")

print(f"\n{'model':<44}{'accuracy':>10}{'macro F1':>10}{'Neg recall':>12}")
for name, acc, f1, rec in rows:
    print(f"{name:<44}{acc:>10.3f}{f1:>10.3f}{rec:>12.3f}")

with open("results_mlp.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "accuracy", "macro_f1", "negative_recall"])
    for name, acc, f1, rec in rows:
        w.writerow([name, f"{acc:.4f}", f"{f1:.4f}", f"{rec:.4f}"])

print("\nprobe sentences (Negative / Neutral / Positive), Logistic Regression vs MLP seed 0")
probes = ["acha hai", "tu acha nhi hai", "koi baat nhi tum tension na lo",
          "mujhe tumse pyar hai", "nikl ja yahan se"]
for text in probes:
    x = np.minimum(vectorize([text], vocab, tok=norm), 1)
    p_lr = softmax(x @ lr.W + lr.b)[0]
    p_nn = mlps[0].predict_proba(x)[0]
    fmt = lambda p: " ".join(f"{v:.2f}" for v in p)
    print(f"{text:<34} LR {fmt(p_lr)}   MLP {fmt(p_nn)}")
