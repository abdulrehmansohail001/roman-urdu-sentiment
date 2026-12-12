import numpy as np

from features import LABELS


def confusion_matrix(y_true, y_pred):
    k = len(LABELS)
    m = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def report(y_true, y_pred):
    m = confusion_matrix(y_true, y_pred)
    tp = np.diag(m).astype(float)
    precision = tp / np.maximum(m.sum(axis=0), 1)
    recall = tp / np.maximum(m.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)

    print("\nconfusion matrix (rows = true, columns = predicted)")
    print(" " * 10 + "".join(f"{l:>10}" for l in LABELS))
    for i, l in enumerate(LABELS):
        print(f"{l:>10}" + "".join(f"{v:>10}" for v in m[i]))

    print("\n" + " " * 10 + f"{'precision':>10}{'recall':>10}{'f1':>10}")
    for i, l in enumerate(LABELS):
        print(f"{l:>10}{precision[i]:>10.3f}{recall[i]:>10.3f}{f1[i]:>10.3f}")
    print(f"\naccuracy: {tp.sum() / m.sum():.3f}   macro F1: {f1.mean():.3f}")
    return m