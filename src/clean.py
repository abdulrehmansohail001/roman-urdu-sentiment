import csv
import re


def clean(text):
    text = text.lower()
    text = re.sub(r"https?://\S+", " ", text)       # remove links
    text = re.sub(r"[^a-z\s]", " ", text)           # keep letters only
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)      # sooooo -> soo
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return clean(text).split()


if __name__ == "__main__":
    with open("data/train.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    for text, label in rows[:8]:
        print(label, "|", text)
        print("      ", tokenize(text))