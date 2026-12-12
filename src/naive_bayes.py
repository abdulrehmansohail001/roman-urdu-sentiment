import numpy as np
from metrics import report
from features import LABELS, build_vocab, load, vectorize


class NaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha  # Laplace smoothing

    def fit(self, X, y):
        k = len(LABELS)
        self.log_prior = np.log(np.bincount(y, minlength=k) / len(y))
        counts = np.array([X[y == c].sum(axis=0) for c in range(k)]) + self.alpha
        self.log_like = np.log(counts / counts.sum(axis=1, keepdims=True))
        return self

    def predict(self, X):
        scores = X @ self.log_like.T + self.log_prior
        return np.argmax(scores, axis=1)


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


if __name__ == "__main__":
    texts, y = load("data/train.csv")
    test_texts, y_test = load("data/test.csv")

    # pick alpha on a validation part of train, never on test
    cut = int(0.8 * len(texts))
    vocab = build_vocab(texts[:cut])
    X_fit = vectorize(texts[:cut], vocab)
    X_val = vectorize(texts[cut:], vocab)
    best_alpha, best_acc = None, -1
    for alpha in [0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0]:
        acc = accuracy(y[cut:], NaiveBayes(alpha).fit(X_fit, y[:cut]).predict(X_val))
        print(f"alpha={alpha}: validation accuracy {acc:.3f}")
        if acc > best_acc:
            best_alpha, best_acc = alpha, acc

    # final model on all training data, scored once on test
    vocab = build_vocab(texts)
    model = NaiveBayes(best_alpha).fit(vectorize(texts, vocab), y)
    pred = model.predict(vectorize(test_texts, vocab))
    baseline = float(np.mean(y_test == np.bincount(y).argmax()))
    print(f"best alpha: {best_alpha}")
    print(f"test accuracy: {accuracy(y_test, pred):.3f}")
    print(f"baseline accuracy: {baseline:.3f}")
    report(y_test, pred)