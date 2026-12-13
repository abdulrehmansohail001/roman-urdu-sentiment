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
        """Like predict, plus the words the model used and the ones that pushed the result."""
        words = list(dict.fromkeys(self.norm(text)))          # unique, in order
        known = [w for w in words if w in self.vocab]
        unknown = [w for w in words if w not in self.vocab]
        label, probs = self.predict(text)
        support = []
        if label != "Unknown":
            k = LABELS.index(label)
            others = [j for j in range(len(LABELS)) if j != k]
            scored = [(w, float(self.W[self.vocab[w], k] - self.W[self.vocab[w], others].mean()))
                      for w in known]
            scored.sort(key=lambda t: -t[1])
            support = [w for w, sc in scored if sc > 0][:3]
        return label, probs, known, unknown, support
