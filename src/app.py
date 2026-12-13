import os
import tkinter as tk

from predictor import Predictor

folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")
predictor = Predictor(folder)

COLORS = {"Positive": "#2e7d32", "Negative": "#c62828", "Neutral": "#546e7a", "Unknown": "#8d6e63"}
BG = "#f5f5f5"
EXAMPLES = ["acha hai", "tu acha nhi hai", "nikl ja yahan se", "mujhe tumse pyar hai"]

root = tk.Tk()
root.title("Roman Urdu Sentiment Classifier")
root.geometry("580x660")
root.minsize(580, 660)
root.configure(bg=BG)

tk.Label(root, text="Roman Urdu Sentiment Classifier", font=("Segoe UI", 16, "bold"), bg=BG).pack(pady=(16, 2))
tk.Label(root, text="Type a comment in Roman Urdu", font=("Segoe UI", 10), bg=BG, fg="#555555").pack()

box = tk.Text(root, height=4, width=60, font=("Segoe UI", 11), wrap="word", relief="solid", bd=1)
box.pack(padx=20, pady=10)
box.focus()

buttons = tk.Frame(root, bg=BG)
buttons.pack()
examples = tk.Frame(root, bg=BG)
examples.pack(pady=(10, 0))

result = tk.Label(root, text="", font=("Segoe UI", 26, "bold"), bg=BG)
result.pack(pady=(16, 0))
note = tk.Label(root, text="", font=("Segoe UI", 10, "italic"), bg=BG, fg="#e65100")
note.pack()

canvas = tk.Canvas(root, width=460, height=100, bg=BG, highlightthickness=0)
canvas.pack(pady=6)

info = tk.Label(root, text="", font=("Segoe UI", 10), bg=BG, justify="left", anchor="w", wraplength=520)
info.pack(padx=30, pady=4, fill="x")

tk.Label(
    root,
    text="Trained on the UCI Roman Urdu dataset. It counts words and ignores word order, so it can be wrong.",
    font=("Segoe UI", 8), bg=BG, fg="#777777", wraplength=520,
).pack(side="bottom", pady=10)


def draw_bars(probs):
    canvas.delete("all")
    for i, (label, p) in enumerate(probs.items()):
        y = 8 + i * 30
        canvas.create_text(4, y + 10, text=label, anchor="w", font=("Segoe UI", 10))
        canvas.create_rectangle(90, y, 390, y + 20, fill="#dddddd", outline="")
        canvas.create_rectangle(90, y, 90 + 300 * p, y + 20, fill=COLORS[label], outline="")
        canvas.create_text(400, y + 10, text=f"{p:.0%}", anchor="w", font=("Segoe UI", 10, "bold"))


def run(event=None):
    text = box.get("1.0", "end").strip()
    if not text:
        return "break"
    label, probs, known, unknown, support = predictor.explain(text)
    result.config(text=label, fg=COLORS[label])
    lines = []
    if label == "Unknown":
        note.config(text="")
        canvas.delete("all")
        lines.append("None of these words are in the model's vocabulary, so it cannot judge.")
    else:
        note.config(text="Low confidence: the model is unsure about this one." if max(probs.values()) < 0.5 else "")
        draw_bars(probs)
        if support:
            lines.append(f"Words that pushed towards {label}: " + ", ".join(support))
        else:
            lines.append("No single word stands out.")
        lines.append("Words the model used: " + ", ".join(known[:12]))
    if unknown:
        lines.append("Not in vocabulary (ignored): " + ", ".join(unknown[:12]))
    info.config(text="\n".join(lines))
    return "break"  # stops Enter from adding a new line


def clear():
    box.delete("1.0", "end")
    result.config(text="")
    note.config(text="")
    canvas.delete("all")
    info.config(text="")
    box.focus()


def use_example(text):
    box.delete("1.0", "end")
    box.insert("1.0", text)
    run()


tk.Button(buttons, text="Predict", width=12, font=("Segoe UI", 10, "bold"), command=run).pack(side="left", padx=4)
tk.Button(buttons, text="Clear", width=8, font=("Segoe UI", 10), command=clear).pack(side="left", padx=4)

tk.Label(examples, text="Try:", font=("Segoe UI", 9), bg=BG, fg="#555555").pack(side="left", padx=(0, 4))
for sample in EXAMPLES:
    tk.Button(examples, text=sample, font=("Segoe UI", 9), command=lambda t=sample: use_example(t)).pack(side="left", padx=2)

box.bind("<Return>", run)

root.mainloop()
