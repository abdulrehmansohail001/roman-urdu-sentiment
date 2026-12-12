import numpy as np

from features import LABELS, build_vocab, load, vectorize
from metrics import report


def softmax(scores):
    scores = scores - scores.max(axis=1, keepdims=True)  # avoid overflow
    e = np.exp(scores)
    return e / e.sum(axis=1, keepdims=True)


class LogisticRegression:
    def __init__(self, lr=2.0, epochs=300, l2=1e-4):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2  # regularization strength

    def fit(self, X, y, verbose=False):
        n, d = X.shape
        k = len(LABELS)
        Y = np.eye(k, dtype=np.float32)[y]          # one-hot labels
        self.W = np.zeros((d, k), dtype=np.float32)
        self.b = np.zeros(k, dtype=np.float32)
        for epoch in range(1, self.epochs + 1):
            P = softmax(X @ self.W + self.b)
            error = P - Y
            self.W -= self.lr * (X.T @ error / n + self.l2 * self.W)
            self.b -= self.lr * error.mean(axis=0)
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
        model = LogisticRegression(l2=l2).fit(X_fit, y[:cut])
        acc = accuracy(y[cut:], model.predict(X_val))
        print(f"l2={l2}: validation accuracy {acc:.3f}")
        if acc > best_acc:
            best_l2, best_acc = l2, acc

    # final model on all training data, scored once on test
    print(f"training final model with l2={best_l2}")
    vocab = build_vocab(texts)
    model = LogisticRegression(l2=best_l2).fit(
        binary(vectorize(texts, vocab)), y, verbose=True
    )
    pred = model.predict(binary(vectorize(test_texts, vocab)))
    print(f"test accuracy: {accuracy(y_test, pred):.3f}")
    report(y_test, pred)