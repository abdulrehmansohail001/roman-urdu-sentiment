import os
import tkinter as tk

from predictor import Predictor

folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")
predictor = Predictor(folder)

COLORS = {"Positive": "#2e7d32", "Negative": "#c62828", "Neutral": "#546e7a", "Unknown": "#8d6e63"}

root = tk.Tk()
root.title("Roman Urdu Sentiment Classifier")
root.geometry("520x360")
root.resizable(False, False)

tk.Label(root, text="Type a Roman Urdu comment", font=("Segoe UI", 12)).pack(pady=(14, 4))
box = tk.Text(root, height=5, width=52, font=("Segoe UI", 11), wrap="word")
box.pack(padx=16)
box.focus()

result = tk.Label(root, text="", font=("Segoe UI", 20, "bold"))
result.pack(pady=(14, 2))
detail = tk.Label(root, text="", font=("Segoe UI", 11))
detail.pack()


def run(event=None):
    text = box.get("1.0", "end").strip()
    if not text:
        return "break"
    label, probs = predictor.predict(text)
    result.config(text=label, fg=COLORS[label])
    if label == "Unknown":
        detail.config(text="None of these words are in the model's vocabulary.")
    else:
        detail.config(text="   ".join(f"{k} {v:.0%}" for k, v in probs.items()))
    return "break"  # stops Enter from adding a new line


tk.Button(root, text="Predict", font=("Segoe UI", 11), width=14, command=run).pack(pady=10)
box.bind("<Return>", run)

root.mainloop()
