import csv

import numpy as np

from features import add_char_ngrams, build_vocab, load, vectorize
from logreg import LogisticRegression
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

settings = [
    ("dictionary, 10000 words", False),
    ("dictionary + char 3-grams, 10000", True),
]

rows = []
for name, chars in settings:
    norm = Normalizer()
    tok = add_char_ngrams(norm) if chars else norm
    vocab = build_vocab(texts, max_words=10000, tok=tok)
    X = vectorize(texts, vocab, tok=tok)
    X_test = vectorize(test_texts, vocab, tok=tok)
    print(f"\n{name}: vocabulary {len(vocab)}")

    nb = NaiveBayes(2.0).fit(X, y)
    rows.append((name, "Naive Bayes", *scores(y_test, nb.predict(X_test))))
    print("  Naive Bayes done")

    np.minimum(X, 1, out=X)            # word present or not, done in place to save memory
    np.minimum(X_test, 1, out=X_test)
    lr = LogisticRegression(lr=0.02, epochs=100, l2=1e-4, optimizer="adam").fit(X, y)
    rows.append((name, "Logistic Regression (Adam)", *scores(y_test, lr.predict(X_test))))
    print("  Logistic Regression done")
    del X, X_test

print(f"\n{'setting':<36}{'model':<28}{'accuracy':>10}{'macro F1':>10}")
for name, model, acc, f1 in rows:
    print(f"{name:<36}{model:<28}{acc:>10.3f}{f1:>10.3f}")

with open("results_extra.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["setting", "model", "accuracy", "macro_f1"])
    for name, model, acc, f1 in rows:
        w.writerow([name, model, f"{acc:.4f}", f"{f1:.4f}"])
