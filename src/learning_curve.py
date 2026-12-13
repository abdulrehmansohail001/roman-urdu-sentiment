import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features import build_vocab, load, vectorize
from logreg import LogisticRegression
from naive_bayes import NaiveBayes
from normalize import Normalizer

texts, y = load("data/train.csv")
test_texts, y_test = load("data/test.csv")
norm = Normalizer()

sizes, nb_acc, lr_acc = [], [], []
print(f"{'training comments':>18}{'Naive Bayes':>14}{'Logistic Regression':>22}")
for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
    n = int(frac * len(texts))
    vocab = build_vocab(texts[:n], max_words=8000, tok=norm)  # vocabulary from this part only
    X = vectorize(texts[:n], vocab, tok=norm)
    X_test = vectorize(test_texts, vocab, tok=norm)

    nb = NaiveBayes(2.0).fit(X, y[:n])
    a_nb = float(np.mean(nb.predict(X_test) == y_test))

    np.minimum(X, 1, out=X)
    np.minimum(X_test, 1, out=X_test)
    lr = LogisticRegression(lr=0.02, epochs=100, l2=1e-4, optimizer="adam",
                            class_weight="balanced").fit(X, y[:n])
    a_lr = float(np.mean(lr.predict(X_test) == y_test))

    sizes.append(n)
    nb_acc.append(a_nb)
    lr_acc.append(a_lr)
    print(f"{n:>18}{a_nb:>14.3f}{a_lr:>22.3f}")

os.makedirs("plots", exist_ok=True)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(sizes, nb_acc, marker="o", label="Naive Bayes")
ax.plot(sizes, lr_acc, marker="o", label="Logistic Regression (Adam)")
ax.set_xlabel("Number of training comments")
ax.set_ylabel("Test accuracy")
ax.set_title("Learning curve")
ax.legend()
fig.tight_layout()
fig.savefig("plots/learning_curve.png", dpi=200)
print("saved plots/learning_curve.png")
