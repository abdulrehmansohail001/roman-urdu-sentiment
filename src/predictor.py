import json

import numpy as np

from features import LABELS
from logreg import softmax
from normalize import Normalizer


class Predictor:
    def __init__(self, folder="model"):
        data = np.load(f"{folder}/lr.npz")
        self.W, self.b = data["W"], data["b"]
        with open(f"{folder}/vocab.json", encoding="utf-8") as f:
            self.vocab = json.load(f)
        self.norm = Normalizer()

    def predict(self, text):
        x = np.zeros((1, len(self.vocab)), dtype=np.float32)
        for w in self.norm(text):
            if w in self.vocab:
                x[0, self.vocab[w]] = 1
        p = softmax(x @ self.W + self.b)[0]
        probs = {l: float(v) for l, v in zip(LABELS, p)}
        if x.sum() == 0:  # no word of the comment is known to the model
            return "Unknown", probs
        return LABELS[int(p.argmax())], probs

    def explain(self, text):
        """Like predict, plus the words that pushed the result and a per-word breakdown."""
        words = list(dict.fromkeys(self.norm(text)))          # unique, in order
        label, probs = self.predict(text)
        support = []
        if label != "Unknown":
            k = LABELS.index(label)
            others = [j for j in range(len(LABELS)) if j != k]
            scored = [(w, float(self.W[self.vocab[w], k] - self.W[self.vocab[w], others].mean()))
                      for w in words if w in self.vocab]
            scored.sort(key=lambda t: -t[1])
            support = [w for w, sc in scored if sc > 0][:3]
        rows = []  # what each word alone points to: its three learned weights as percentages
        for w in words[:30]:
            if w in self.vocab:
                p = softmax(self.W[self.vocab[w]][None, :])[0]
                rows.append((w, {l: float(v) for l, v in zip(LABELS, p)}))
            else:
                rows.append((w, None))
        return label, probs, support, rows
