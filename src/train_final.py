import json
import os

import numpy as np

from features import build_vocab, load, vectorize
from logreg import LogisticRegression, binary
from normalize import Normalizer

texts, y = load("data/train.csv")

norm = Normalizer()  # dictionary normalization
vocab = build_vocab(texts, tok=norm)
X = binary(vectorize(texts, vocab, tok=norm))
model = LogisticRegression(l2=1e-5).fit(X, y, verbose=True)

os.makedirs("model", exist_ok=True)
np.savez("model/lr.npz", W=model.W, b=model.b)
with open("model/vocab.json", "w", encoding="utf-8") as f:
    json.dump(vocab, f)
print("saved model to the model folder")
