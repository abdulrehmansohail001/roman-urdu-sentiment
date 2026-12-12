import json
from collections import Counter

import numpy as np

from features import load
from normalize import Normalizer

texts, _ = load("data/train.csv")
norm = Normalizer()
counts = Counter(w for t in texts for w in norm(t))
vocab = json.load(open("model/vocab.json", encoding="utf-8"))
W = np.load("model/lr.npz")["W"]

print(f"{'word':<12}{'in train':>9}   weights: Negative  Neutral  Positive")
for w in ["nikl", "dafa", "khabees", "beghairat", "manhoos", "pyara", "acha", "bura", "bekar"]:
    if w in vocab:
        print(f"{w:<12}{counts[w]:>7}x   " + "  ".join(f"{v:>+8.2f}" for v in W[vocab[w]]))
    else:
        print(f"{w:<12}not in vocabulary")
