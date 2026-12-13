import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features import LABELS, load, vectorize
from metrics import confusion_matrix
from normalize import Normalizer

os.makedirs("plots", exist_ok=True)

# 1. confusion matrix of the final model on the test set
data = np.load("model/lr.npz")
with open("model/vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)
test_texts, y_test = load("data/test.csv")
X = np.minimum(vectorize(test_texts, vocab, tok=Normalizer()), 1)
pred = np.argmax(X @ data["W"] + data["b"], axis=1)
m = confusion_matrix(y_test, pred)

fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(m, cmap="Blues")
ax.set_xticks(range(3), LABELS)
ax.set_yticks(range(3), LABELS)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Final model: confusion matrix (test set)")
for i in range(3):
    for j in range(3):
        ax.text(j, i, m[i, j], ha="center", va="center",
                color="white" if m[i, j] > m.max() / 2 else "black")
fig.tight_layout()
fig.savefig("plots/confusion_matrix.png", dpi=200)
plt.close(fig)

# 2. accuracy of every experiment setting
with open("results.csv", newline="") as f:
    rows = list(csv.DictReader(f))
baseline = next(float(r["accuracy"]) for r in rows if r["model"] == "-")
settings = []
acc = {}
for r in rows:
    if r["model"] == "-":
        continue
    if r["setting"] not in settings:
        settings.append(r["setting"])
    acc[(r["setting"], r["model"])] = float(r["accuracy"])

models = ["Naive Bayes", "Logistic Regression (Adam)"]
x = np.arange(len(settings))
fig, ax = plt.subplots(figsize=(10, 5))
for k, model in enumerate(models):
    ax.bar(x + (k - 0.5) * 0.38, [acc[(s, model)] for s in settings], 0.38, label=model)
ax.axhline(baseline, color="gray", linestyle="--", label="majority baseline")
ax.set_xticks(x, settings, rotation=20, ha="right")
ax.set_ylim(0.4, 0.75)
ax.set_ylabel("Test accuracy")
ax.set_title("Accuracy by setting")
ax.legend(loc="upper center", ncol=3)
fig.tight_layout()
fig.savefig("plots/accuracy_by_setting.png", dpi=200)
print("saved plots to the plots folder")
