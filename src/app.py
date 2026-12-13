import os
import tkinter as tk
from tkinter import ttk

from predictor import Predictor

folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")
predictor = Predictor(folder)

ORDER = ["Negative", "Neutral", "Positive"]
COLORS = {"Positive": "#2f9e44", "Negative": "#e03131", "Neutral": "#6c7a89", "Unknown": "#8d6e63"}
BG, CARD, BORDER = "#eef1f6", "#ffffff", "#d9dee8"
INK, MUTED = "#1f2a44", "#7b8499"
ACCENT, ACCENT_HOVER = "#3b5bdb", "#2f4ac0"
PLACEHOLDER = "Type or paste a Roman Urdu comment here..."

root = tk.Tk()
root.title("Roman Urdu Sentiment Classifier")
root.geometry("1020x660")
root.minsize(1020, 660)
root.configure(bg=BG)

state = {"placeholder": False, "anim": None}


def make_button(parent, text, command, bg, hover, fg="white"):
    b = tk.Button(parent, text=text, command=command, bg=bg, fg=fg, activebackground=hover,
                  activeforeground=fg, relief="flat", bd=0, cursor="hand2",
                  font=("Segoe UI", 10, "bold"), padx=22, pady=8)
    b.bind("<Enter>", lambda e: b.config(bg=hover))
    b.bind("<Leave>", lambda e: b.config(bg=bg))
    return b


# ---------- header ----------
header = tk.Frame(root, bg=INK, height=72)
header.pack(fill="x")
header.pack_propagate(False)
tk.Label(header, text="Roman Urdu Sentiment Classifier", font=("Segoe UI", 17, "bold"),
         bg=INK, fg="white").pack(anchor="w", padx=26, pady=(12, 0))
tk.Label(header, text="Naive Bayes and Logistic Regression written from scratch  |  CS344 Artificial Intelligence",
         font=("Segoe UI", 9), bg=INK, fg="#aab4c8").pack(anchor="w", padx=26)

tk.Label(root, text="Trained on the UCI Roman Urdu dataset. It counts words and ignores word order, so it can be wrong.",
         font=("Segoe UI", 8), bg=BG, fg=MUTED).pack(side="bottom", pady=6)

body = tk.Frame(root, bg=BG)
body.pack(fill="both", expand=True, padx=16, pady=(14, 0))

left = tk.Frame(body, bg=CARD, width=500, highlightthickness=1, highlightbackground=BORDER)
left.pack(side="left", fill="y")
left.pack_propagate(False)
right = tk.Frame(body, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
right.pack(side="left", fill="both", expand=True, padx=(14, 0))

# ---------- left card: input and overall result ----------
tk.Label(left, text="YOUR COMMENT", font=("Segoe UI", 8, "bold"), bg=CARD, fg=MUTED).pack(anchor="w", padx=22, pady=(18, 4))
box = tk.Text(left, height=5, width=48, font=("Segoe UI", 11), wrap="word", relief="flat", bg="#f8f9fc",
              fg=INK, insertbackground=INK, highlightthickness=1, highlightbackground=BORDER,
              highlightcolor=ACCENT, padx=10, pady=8)
box.pack(padx=22)

buttons = tk.Frame(left, bg=CARD)
buttons.pack(anchor="w", padx=22, pady=12)

tk.Frame(left, bg=BORDER, height=1).pack(fill="x", padx=22, pady=(4, 10))
tk.Label(left, text="RESULT", font=("Segoe UI", 8, "bold"), bg=CARD, fg=MUTED).pack(anchor="w", padx=22)

result = tk.Label(left, text="", bg=CARD)
result.pack(pady=(10, 2))
note = tk.Label(left, text="", font=("Segoe UI", 10, "italic"), bg=CARD, fg="#e8590c")
note.pack()

canvas = tk.Canvas(left, width=440, height=96, bg=CARD, highlightthickness=0)
canvas.pack(pady=4)

info = tk.Label(left, text="", font=("Segoe UI", 10), bg=CARD, fg=INK, justify="left", anchor="w", wraplength=440)
info.pack(padx=22, pady=4, fill="x")

# ---------- right card: per-word breakdown ----------
tk.Label(right, text="Word by word", font=("Segoe UI", 13, "bold"), bg=CARD, fg=INK).pack(anchor="w", padx=20, pady=(16, 4))
legend = tk.Frame(right, bg=CARD)
legend.pack(anchor="w", padx=20)
for name in ORDER:
    tk.Label(legend, bg=COLORS[name], width=2).pack(side="left", padx=(0, 4))
    tk.Label(legend, text=name, font=("Segoe UI", 9), bg=CARD, fg=INK).pack(side="left", padx=(0, 14))

holder = tk.Frame(right, bg=CARD)
holder.pack(fill="both", expand=True, padx=(20, 12), pady=10)
scroll = ttk.Scrollbar(holder, orient="vertical")
scroll.pack(side="right", fill="y")
wcanvas = tk.Canvas(holder, width=380, height=360, bg="#fbfcfe", highlightthickness=1,
                    highlightbackground=BORDER, yscrollcommand=scroll.set)
wcanvas.pack(side="left", fill="both", expand=True)
scroll.config(command=wcanvas.yview)
wcanvas.bind("<MouseWheel>", lambda e: wcanvas.yview_scroll(int(-e.delta / 120), "units"))

tk.Label(right, text="Each bar shows what that one word alone points to (its learned weights as percentages). "
                     "The final answer adds all words together, so these will not match the total.",
         font=("Segoe UI", 8), bg=CARD, fg=MUTED, wraplength=400, justify="left").pack(anchor="w", padx=20, pady=(0, 12))


# ---------- drawing ----------
def show_empty_result():
    result.config(text="Your result will appear here", bg=CARD, fg="#9aa3b2",
                  font=("Segoe UI", 11, "italic"), padx=0, pady=14)


def show_result(label):
    result.config(text=label, bg=COLORS[label], fg="white", font=("Segoe UI", 20, "bold"), padx=34, pady=6)


def draw_bars(probs, t):
    canvas.delete("all")
    for i, (label, p) in enumerate(probs.items()):
        y = 16 + i * 30
        canvas.create_text(4, y, text=label, anchor="w", font=("Segoe UI", 10), fill=INK)
        canvas.create_line(91, y, 357, y, width=14, capstyle="round", fill="#e6e9f0")
        length = 266 * p * t
        if length >= 1:
            canvas.create_line(91, y, 91 + length, y, width=14, capstyle="round", fill=COLORS[label])
        canvas.create_text(376, y, text=f"{p:.0%}", anchor="w", font=("Segoe UI", 10, "bold"), fill=INK)


def draw_words(rows, t, reset=False):
    wcanvas.delete("all")
    y = 10
    for word, probs in rows:
        shown = word if len(word) <= 14 else word[:13] + "..."
        wcanvas.create_text(10, y + 11, text=shown, anchor="w", font=("Segoe UI", 10), fill=INK)
        if probs is None:
            wcanvas.create_text(128, y + 11, text="not in vocabulary, ignored", anchor="w",
                                fill="#9aa3b2", font=("Segoe UI", 9, "italic"))
        else:
            x = 128
            for name in ORDER:
                width = 220 * probs[name] * t
                wcanvas.create_rectangle(x, y, x + width, y + 22, fill=COLORS[name], outline="")
                if width >= 30:
                    wcanvas.create_text(x + width / 2, y + 11, text=f"{probs[name]:.0%}",
                                        fill="white", font=("Segoe UI", 9, "bold"))
                x += width
        y += 32
    wcanvas.config(scrollregion=(0, 0, 360, y + 6))
    if reset:
        wcanvas.yview_moveto(0)


def animate(probs, rows, frame=0, steps=14):
    t = 1 - (1 - frame / steps) ** 3  # starts fast, slows down at the end
    if probs:
        draw_bars(probs, t)
    draw_words(rows, t, reset=(frame == 0))
    if frame < steps:
        state["anim"] = root.after(18, lambda: animate(probs, rows, frame + 1, steps))


# ---------- input box ----------
def show_placeholder():
    box.delete("1.0", "end")
    box.insert("1.0", PLACEHOLDER)
    box.config(fg="#9aa3b2")
    state["placeholder"] = True


def on_focus_in(event=None):
    if state["placeholder"]:
        box.delete("1.0", "end")
        box.config(fg=INK)
        state["placeholder"] = False


def on_focus_out(event=None):
    if not box.get("1.0", "end").strip():
        show_placeholder()


def get_text():
    return "" if state["placeholder"] else box.get("1.0", "end").strip()


# ---------- actions ----------
def run(event=None):
    text = get_text()
    if not text:
        return "break"
    if state["anim"]:
        root.after_cancel(state["anim"])
    label, probs, support, rows = predictor.explain(text)
    show_result(label)
    if label == "Unknown":
        note.config(text="")
        canvas.delete("all")
        info.config(text="None of these words are in the model's vocabulary, so it cannot judge.")
        animate(None, rows)
    else:
        note.config(text="Low confidence: the model is unsure about this one." if max(probs.values()) < 0.5 else "")
        if support:
            info.config(text=f"Words that pushed towards {label}: " + ", ".join(support))
        else:
            info.config(text="No single word stands out.")
        animate(probs, rows)
    return "break"  # stops Enter from adding a new line


def clear():
    if state["anim"]:
        root.after_cancel(state["anim"])
    show_placeholder()
    show_empty_result()
    note.config(text="")
    canvas.delete("all")
    wcanvas.delete("all")
    info.config(text="")
    root.focus_set()


make_button(buttons, "Predict", run, ACCENT, ACCENT_HOVER).pack(side="left", padx=(0, 8))
make_button(buttons, "Clear", clear, "#e9ecf3", "#dde1eb", fg="#3d4659").pack(side="left")

box.bind("<Return>", run)
box.bind("<FocusIn>", on_focus_in)
box.bind("<FocusOut>", on_focus_out)

show_placeholder()
show_empty_result()
root.mainloop()
