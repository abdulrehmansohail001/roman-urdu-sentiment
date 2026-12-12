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
