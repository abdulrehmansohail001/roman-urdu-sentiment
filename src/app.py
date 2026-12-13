import os
import tkinter as tk

from predictor import Predictor

folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")
predictor = Predictor(folder)

ORDER = ["Negative", "Neutral", "Positive"]
COLORS = {"Positive": "#2e7d32", "Negative": "#c62828", "Neutral": "#546e7a", "Unknown": "#8d6e63"}
BG = "#f5f5f5"
EXAMPLES = ["acha hai", "tu acha nhi hai", "nikl ja yahan se", "mujhe tumse pyar hai"]

root = tk.Tk()
root.title("Roman Urdu Sentiment Classifier")
root.geometry("1020x640")
root.minsize(1020, 640)
root.configure(bg=BG)

left = tk.Frame(root, bg=BG, width=520)
left.pack(side="left", fill="y", padx=(10, 0))
left.pack_propagate(False)
right = tk.Frame(root, bg=BG)
right.pack(side="left", fill="both", expand=True, padx=10)

# ---------- left side: input and overall result ----------
tk.Label(left, text="Roman Urdu Sentiment Classifier", font=("Segoe UI", 16, "bold"), bg=BG).pack(pady=(16, 2))
tk.Label(left, text="Type a comment in Roman Urdu", font=("Segoe UI", 10), bg=BG, fg="#555555").pack()

box = tk.Text(left, height=4, width=56, font=("Segoe UI", 11), wrap="word", relief="solid", bd=1)
box.pack(padx=10, pady=10)
box.focus()

buttons = tk.Frame(left, bg=BG)
buttons.pack()
examples = tk.Frame(left, bg=BG)
examples.pack(pady=(10, 0))

result = tk.Label(left, text="", font=("Segoe UI", 26, "bold"), bg=BG)
result.pack(pady=(16, 0))
note = tk.Label(left, text="", font=("Segoe UI", 10, "italic"), bg=BG, fg="#e65100")
note.pack()

canvas = tk.Canvas(left, width=460, height=100, bg=BG, highlightthickness=0)
canvas.pack(pady=6)

info = tk.Label(left, text="", font=("Segoe UI", 10), bg=BG, justify="left", anchor="w", wraplength=470)
info.pack(padx=20, pady=4, fill="x")

# ---------- right side: per-word breakdown ----------
tk.Label(right, text="Word by word", font=("Segoe UI", 13, "bold"), bg=BG).pack(pady=(16, 2), anchor="w")
legend = tk.Frame(right, bg=BG)
legend.pack(anchor="w")
for name in ORDER:
    tk.Label(legend, bg=COLORS[name], width=2).pack(side="left", padx=(0, 3))
    tk.Label(legend, text=name, font=("Segoe UI", 9), bg=BG).pack(side="left", padx=(0, 12))

holder = tk.Frame(right, bg=BG)
holder.pack(fill="both", expand=True, pady=6)
scroll = tk.Scrollbar(holder, orient="vertical")
scroll.pack(side="right", fill="y")
wcanvas = tk.Canvas(holder, width=400, height=380, bg="white", highlightthickness=1,
                    highlightbackground="#cccccc", yscrollcommand=scroll.set)
wcanvas.pack(side="left", fill="both", expand=True)
scroll.config(command=wcanvas.yview)
wcanvas.bind("<MouseWheel>", lambda e: wcanvas.yview_scroll(int(-e.delta / 120), "units"))

tk.Label(
    right,
    text="Each bar shows what that one word alone points to (its learned weights as percentages). "
         "The final answer adds all words together, so these will not match the total.",
    font=("Segoe UI", 8), bg=BG, fg="#777777", wraplength=400, justify="left",
).pack(anchor="w", pady=(0, 4))

tk.Label(
    root,
    text="Trained on the UCI Roman Urdu dataset. It counts words and ignores word order, so it can be wrong.",
    font=("Segoe UI", 8), bg=BG, fg="#777777",
).pack(side="bottom", pady=6)


def draw_bars(probs):
    canvas.delete("all")
    for i, (label, p) in enumerate(probs.items()):
        y = 8 + i * 30
        canvas.create_text(4, y + 10, text=label, anchor="w", font=("Segoe UI", 10))
        canvas.create_rectangle(90, y, 390, y + 20, fill="#dddddd", outline="")
        canvas.create_rectangle(90, y, 90 + 300 * p, y + 20, fill=COLORS[label], outline="")
        canvas.create_text(400, y + 10, text=f"{p:.0%}", anchor="w", font=("Segoe UI", 10, "bold"))


def draw_words(rows):
    wcanvas.delete("all")
    y = 8
    for word, probs in rows:
        shown = word if len(word) <= 14 else word[:13] + "..."
        wcanvas.create_text(6, y + 11, text=shown, anchor="w", font=("Segoe UI", 10))
        if probs is None:
            wcanvas.create_text(120, y + 11, text="not in vocabulary, ignored", anchor="w",
                                fill="#999999", font=("Segoe UI", 9, "italic"))
        else:
            x = 120
            for name in ORDER:
                width = 250 * probs[name]
                wcanvas.create_rectangle(x, y, x + width, y + 22, fill=COLORS[name], outline="")
                if width >= 30:
                    wcanvas.create_text(x + width / 2, y + 11, text=f"{probs[name]:.0%}",
                                        fill="white", font=("Segoe UI", 9, "bold"))
                x += width
        y += 30
    wcanvas.config(scrollregion=(0, 0, 380, y + 6))
    wcanvas.yview_moveto(0)


def run(event=None):
    text = box.get("1.0", "end").strip()
    if not text:
        return "break"
    label, probs, support, rows = predictor.explain(text)
    result.config(text=label, fg=COLORS[label])
    draw_words(rows)
    if label == "Unknown":
        note.config(text="")
        canvas.delete("all")
        info.config(text="None of these words are in the model's vocabulary, so it cannot judge.")
    else:
        note.config(text="Low confidence: the model is unsure about this one." if max(probs.values()) < 0.5 else "")
        draw_bars(probs)
        if support:
            info.config(text=f"Words that pushed towards {label}: " + ", ".join(support))
        else:
            info.config(text="No single word stands out.")
    return "break"  # stops Enter from adding a new line


def clear():
    box.delete("1.0", "end")
    result.config(text="")
    note.config(text="")
    canvas.delete("all")
    wcanvas.delete("all")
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
