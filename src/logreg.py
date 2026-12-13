import numpy as np

from features import LABELS, build_vocab, load, vectorize
from metrics import report


def softmax(scores):
    scores = scores - scores.max(axis=1, keepdims=True)  # avoid overflow
    e = np.exp(scores)
    return e / e.sum(axis=1, keepdims=True)


class LogisticRegression:
    def __init__(self, lr=2.0, epochs=800, l2=1e-4, optimizer="gd", class_weight=None):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2  # regularization strength
        self.optimizer = optimizer  # "gd" = plain gradient descent, "adam"
        self.class_weight = class_weight  # None, or "balanced"

    def fit(self, X, y, verbose=False):
        n, d = X.shape
        k = len(LABELS)
        Y = np.eye(k, dtype=np.float32)[y]          # one-hot labels
        if self.class_weight == "balanced":
            counts = np.bincount(y, minlength=k)
            w = (n / (k * counts))[y].astype(np.float32)  # rarer classes count more
        else:
            w = np.ones(n, dtype=np.float32)
        self.W = np.zeros((d, k), dtype=np.float32)
        self.b = np.zeros(k, dtype=np.float32)
        mW, vW = np.zeros_like(self.W), np.zeros_like(self.W)  # Adam memory
        mb, vb = np.zeros_like(self.b), np.zeros_like(self.b)
        for epoch in range(1, self.epochs + 1):
            P = softmax(X @ self.W + self.b)
            error = (P - Y) * w[:, None]
            gW = X.T @ error / n + self.l2 * self.W
            gb = error.mean(axis=0)
            if self.optimizer == "adam":
                # each weight gets its own step size, so rare words learn faster
                mW = 0.9 * mW + 0.1 * gW
                vW = 0.999 * vW + 0.001 * gW**2
                mb = 0.9 * mb + 0.1 * gb
                vb = 0.999 * vb + 0.001 * gb**2
                c1, c2 = 1 - 0.9**epoch, 1 - 0.999**epoch
                self.W -= self.lr * (mW / c1) / (np.sqrt(vW / c2) + 1e-8)
                self.b -= self.lr * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)
            else:
                self.W -= self.lr * gW
                self.b -= self.lr * gb
            if verbose and epoch % 50 == 0:
                loss = -np.mean(np.log(P[np.arange(n), y] + 1e-9))
                print(f"  epoch {epoch}: loss {loss:.4f}")
        return self

    def predict(self, X):
        return np.argmax(X @ self.W + self.b, axis=1)


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def binary(X):
    return np.minimum(X, 1)  # word present or not


if __name__ == "__main__":
    texts, y = load("data/train.csv")
    test_texts, y_test = load("data/test.csv")

    # pick regularization on a validation part of train, never on test
    cut = int(0.8 * len(texts))
    vocab = build_vocab(texts[:cut])
    X_fit = binary(vectorize(texts[:cut], vocab))
    X_val = binary(vectorize(texts[cut:], vocab))
    best_l2, best_acc = None, -1
    for l2 in [1e-5, 1e-4, 1e-3]:
        model = LogisticRegression(lr=0.02, epochs=100, l2=l2, optimizer="adam").fit(X_fit, y[:cut])
        acc = accuracy(y[cut:], model.predict(X_val))
        print(f"l2={l2}: validation accuracy {acc:.3f}")
        if acc > best_acc:
            best_l2, best_acc = l2, acc

    # final model on all training data, scored once on test
    print(f"training final model with l2={best_l2}")
    vocab = build_vocab(texts)
    model = LogisticRegression(lr=0.02, epochs=100, l2=best_l2, optimizer="adam").fit(
        binary(vectorize(texts, vocab)), y, verbose=True
    )
    pred = model.predict(binary(vectorize(test_texts, vocab)))
    print(f"test accuracy: {accuracy(y_test, pred):.3f}")
    report(y_test, pred)
