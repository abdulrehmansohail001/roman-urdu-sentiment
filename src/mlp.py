import numpy as np

from features import LABELS
from logreg import softmax


class MLP:
    """Neural network with one hidden layer (ReLU), trained with Adam on mini-batches."""

    def __init__(self, hidden=64, lr=0.002, epochs=15, l2=1e-4, batch=256,
                 class_weight=None, seed=0):
        self.hidden = hidden
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.batch = batch
        self.class_weight = class_weight
        self.seed = seed

    def _forward(self, X):
        H = np.maximum(X @ self.p["W1"] + self.p["b1"], 0)   # hidden layer, ReLU
        return H, softmax(H @ self.p["W2"] + self.p["b2"])

    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        k, h = len(LABELS), self.hidden
        self.p = {
            "W1": (rng.standard_normal((d, h)) * np.sqrt(2 / d)).astype(np.float32),
            "b1": np.zeros(h, dtype=np.float32),
            "W2": (rng.standard_normal((h, k)) * np.sqrt(2 / h)).astype(np.float32),
            "b2": np.zeros(k, dtype=np.float32),
        }
        m = {key: np.zeros_like(val) for key, val in self.p.items()}  # Adam memory
        v = {key: np.zeros_like(val) for key, val in self.p.items()}
        Y = np.eye(k, dtype=np.float32)[y]
        if self.class_weight == "balanced":
            counts = np.bincount(y, minlength=k)
            w = (n / (k * counts))[y].astype(np.float32)
        else:
            w = np.ones(n, dtype=np.float32)

        best_acc, best_p, step = -1.0, None, 0
        self.best_epoch = self.epochs
        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(n)
            for s in range(0, n, self.batch):
                idx = order[s:s + self.batch]
                Xb, Yb, wb = X[idx], Y[idx], w[idx]
                H, P = self._forward(Xb)
                dZ2 = (P - Yb) * wb[:, None] / len(idx)      # error at the output
                dH = (dZ2 @ self.p["W2"].T) * (H > 0)         # error sent back to the hidden layer
                grads = {
                    "W2": H.T @ dZ2 + self.l2 * self.p["W2"],
                    "b2": dZ2.sum(axis=0),
                    "W1": Xb.T @ dH + self.l2 * self.p["W1"],
                    "b1": dH.sum(axis=0),
                }
                step += 1
                for key, g in grads.items():
                    m[key] = 0.9 * m[key] + 0.1 * g
                    v[key] = 0.999 * v[key] + 0.001 * g * g
                    mh = m[key] / (1 - 0.9 ** step)
                    vh = v[key] / (1 - 0.999 ** step)
                    self.p[key] -= self.lr * mh / (np.sqrt(vh) + 1e-8)
            if X_val is not None:
                acc = float(np.mean(self.predict(X_val) == y_val))
                if verbose:
                    print(f"  epoch {epoch}: validation accuracy {acc:.3f}")
                if acc > best_acc:  # keep the best epoch (early stopping)
                    best_acc, self.best_epoch = acc, epoch
                    best_p = {key: val.copy() for key, val in self.p.items()}
        if best_p is not None:
            self.p = best_p
        return self

    def predict_proba(self, X):
        return self._forward(X)[1]

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
