from predictor import Predictor

p = Predictor()
print("Roman Urdu sentiment demo. Type a comment (press Enter on an empty line to quit).")
while True:
    text = input("\n> ").strip()
    if not text:
        break
    label, probs = p.predict(text)
    if label == "Unknown":
        print("Unknown | none of these words appear in the model's vocabulary")
        continue
    print(label, "|", "  ".join(f"{k} {v:.0%}" for k, v in probs.items()))
