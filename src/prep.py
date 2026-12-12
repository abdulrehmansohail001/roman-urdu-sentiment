import csv
from collections import Counter
import numpy as np

VALID = {"positive": "Positive", "negative": "Negative",
         "neative": "Negative", "neutral": "Neutral"}

rows, seen, skipped = [], set(), 0
with open("data/data.csv", encoding="utf-8-sig", errors="replace", newline="") as f:
    for r in csv.reader(f):
        if len(r) < 2:
            skipped += 1
            continue
        text, label = r[0].strip(), VALID.get(r[1].strip().lower())
        # drop empty, unknown-label and duplicate comments
        if not text or not label or text.lower() in seen:
            skipped += 1
            continue
        seen.add(text.lower())
        rows.append((text, label))

# fixed seed so the split is the same every run
order = np.random.default_rng(42).permutation(len(rows))
cut = int(0.8 * len(rows))
train = [rows[i] for i in order[:cut]]
test = [rows[i] for i in order[cut:]]

for name, part in (("train", train), ("test", test)):
    with open(f"data/{name}.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(part)

majority = Counter(l for _, l in train).most_common(1)[0][0]
acc = sum(l == majority for _, l in test) / len(test)

print("kept:", len(rows), "skipped:", skipped)
print("train labels:", Counter(l for _, l in train))
print(f"baseline (always {majority}) accuracy: {acc:.3f}")