import os
import tkinter as tk
from tkinter import ttk

from predictor import Predictor

folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")
predictor = Predictor(folder)

ORDER = ["Negative", "Neutral", "Positive"]
KEYS = ["BG", "CARD", "FIELD", "BORDER", "INK", "MUTED", "FAINT", "ACCENT", "ACCENT_HOVER",
        "HEADER", "ON_ACCENT", "WARN", "CLEAR_HOVER", "Positive", "Negative", "Neutral", "Unknown"]
THEMES = {
    "dark": dict(zip(KEYS, ["#1e1e2e", "#2a2a3d", "#232335", "#3f3f5a", "#ececf6", "#b0b0cc", "#7f7f9e",
                            "#a594f9", "#bcaffc", "#171724", "#14141f", "#ffb86c", "#52527a",
                            "#4fd1a1", "#f7768e", "#9aa5ce", "#d7b377"])),
    "light": dict(zip(KEYS, ["#dfe3f0", "#eef0f8", "#e4e7f2", "#c6cade", "#24243a", "#55557a", "#8787a6",
                             "#6a55d9", "#5843c4", "#d2d5ea", "#f4f3fd", "#a34f0c", "#b4b9d4",
                             "#17815c", "#c22f4e", "#56628c", "#85611f"])),
}
globals().update(THEMES["dark"])
COLORS = {k: THEMES["dark"][k] for k in ["Positive", "Negative", "Neutral", "Unknown"]}
FONT = "Segoe UI"
PLACEHOLDER = "Type or paste a Roman Urdu comment here..."

root = tk.Tk()
root.title("Roman Urdu Sentiment Classifier")
root.geometry("1040x610+40+10")
root.minsize(1040, 600)
root.configure(bg=BG)

state = {"placeholder": False, "anim": None, "mode": "dark", "last": None}


def label(parent, text, size=10, color=INK, weight="normal", **kw):
    return tk.Label(parent, text=text, font=(FONT, size, weight), bg=parent["bg"], fg=color, **kw)


def card(parent, **kw):
    return tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=BORDER, **kw)


def button(parent, text, command, bg, hover, fg):
    # colours are given as palette names, so hovering always uses the current theme
    g = globals()
    b = tk.Button(parent, text=text, command=command, bg=g[bg], fg=g[fg], activebackground=g[hover],
                  activeforeground=g[fg], relief="flat", bd=0, cursor="hand2",
                  font=(FONT, 10, "bold"), padx=26, pady=8)
    b.bind("<Enter>", lambda e: b.config(bg=g[hover]))
    b.bind("<Leave>", lambda e: b.config(bg=g[bg]))
    return b


# ---------- header ----------
header = tk.Frame(root, bg=HEADER)
header.pack(fill="x")
toggle = button(header, "Light mode", lambda: toggle_theme(), "BORDER", "CLEAR_HOVER", "INK")
toggle.pack(side="right", padx=24)
label(header, "Roman Urdu Sentiment Classifier", 17, ACCENT, "bold").pack(anchor="w", padx=28, pady=(8, 0))
label(header, "Naive Bayes and Logistic Regression written from scratch  |  CS344 Artificial Intelligence",
      9, MUTED).pack(anchor="w", padx=28, pady=(0, 8))

label(root, "Trained on the UCI Roman Urdu dataset. It counts words and ignores word order, so it can be wrong.",
      8, MUTED).pack(side="bottom", pady=8)

body = tk.Frame(root, bg=BG)
body.pack(fill="both", expand=True, padx=20, pady=(12, 0))

left = card(body, width=500)
left.pack(side="left", fill="y")
left.pack_propagate(False)
right = card(body)
right.pack(side="left", fill="both", expand=True, padx=(16, 0))

# ---------- left card ----------
label(left, "Your comment", 12, weight="bold").pack(anchor="w", padx=24, pady=(18, 8))
box = tk.Text(left, height=3, width=1, font=(FONT, 11), wrap="word", relief="flat", bg=FIELD, fg=INK,
              insertbackground=INK, highlightthickness=1, highlightbackground=BORDER,
              highlightcolor=ACCENT, padx=12, pady=10)
box.pack(fill="x", padx=24)

buttons = tk.Frame(left, bg=CARD)
buttons.pack(anchor="w", padx=24, pady=12)

tk.Frame(left, bg=BORDER, height=1).pack(fill="x", padx=24, pady=(2, 8))
result = label(left, "")
result.pack(pady=(6, 2))
note = label(left, "", 10, WARN)
note.pack()

canvas = tk.Canvas(left, width=450, height=96, bg=CARD, highlightthickness=0)
canvas.pack(pady=4)

info = label(left, "", wraplength=440, justify="left", anchor="w")
info.pack(fill="x", padx=24, pady=4)

# ---------- right card ----------
label(right, "Word by word", 12, weight="bold").pack(anchor="w", padx=22, pady=(18, 6))
legend = tk.Frame(right, bg=CARD)
legend.pack(anchor="w", padx=22)
for name in ORDER:
    label(legend, "●", 11, COLORS[name]).pack(side="left")
    label(legend, name, 9, MUTED).pack(side="left", padx=(2, 14))

label(right, "Each bar shows what that one word alone points to (its learned weights as percentages). "
             "The final answer adds all words together, so these will not match the total.",
      8, MUTED, wraplength=420, justify="left").pack(side="bottom", anchor="w", padx=22, pady=(0, 14))

holder = tk.Frame(right, bg=CARD)
holder.pack(fill="both", expand=True, padx=(22, 12), pady=10)
style = ttk.Style()
style.theme_use("clam")


def style_scrollbar():
    style.configure("Vertical.TScrollbar", background=BORDER, troughcolor=FIELD, bordercolor=FIELD,
                    lightcolor=BORDER, darkcolor=BORDER, arrowcolor=MUTED)


style_scrollbar()
scroll = ttk.Scrollbar(holder, orient="vertical")
scroll.pack(side="right", fill="y")
wcanvas = tk.Canvas(holder, width=380, height=300, bg=CARD, highlightthickness=0,
                    yscrollcommand=scroll.set)
wcanvas.pack(side="left", fill="both", expand=True)
scroll.config(command=wcanvas.yview)
wcanvas.bind("<MouseWheel>", lambda e: wcanvas.yview_scroll(int(-e.delta / 120), "units"))


# ---------- drawing ----------
def show_empty_result():
    result.config(text="Your result will appear here", bg=CARD, fg=FAINT,
                  font=(FONT, 11), padx=0, pady=14)


def show_result(name):
    result.config(text=name, bg=COLORS[name], fg=ON_ACCENT, font=(FONT, 19, "bold"), padx=38, pady=6)


def draw_bars(probs, t):
    canvas.delete("all")
    for i, (name, p) in enumerate(probs.items()):
        y = 16 + i * 30
        canvas.create_text(2, y, text=name, anchor="w", font=(FONT, 10), fill=INK)
        canvas.create_line(92, y, 380, y, width=10, capstyle="round", fill=FIELD)
        length = 288 * p * t
        if length >= 1:
            canvas.create_line(92, y, 92 + length, y, width=10, capstyle="round", fill=COLORS[name])
        canvas.create_text(398, y, text=f"{p:.0%}", anchor="w", font=(FONT, 10, "bold"), fill=INK)


def draw_words(rows, t, reset=False):
    wcanvas.delete("all")
    y = 6
    for word, probs in rows:
        shown = word if len(word) <= 14 else word[:13] + "..."
        wcanvas.create_text(2, y + 11, text=shown, anchor="w", font=(FONT, 10), fill=INK)
        if probs is None:
            wcanvas.create_text(120, y + 11, text="not in vocabulary, ignored", anchor="w",
                                fill=FAINT, font=(FONT, 9, "italic"))
        else:
            x = 120
            for name in ORDER:
                width = 250 * probs[name] * t
                wcanvas.create_rectangle(x, y, x + width, y + 22, fill=COLORS[name], outline="")
                if width >= 32:
                    wcanvas.create_text(x + width / 2, y + 11, text=f"{probs[name]:.0%}",
                                        fill=ON_ACCENT, font=(FONT, 9, "bold"))
                x += width
        y += 34
    wcanvas.config(scrollregion=(0, 0, 370, y))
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
    box.config(fg=FAINT)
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
    name, probs, support, rows = predictor.explain(text)
    state["last"] = (None if name == "Unknown" else probs, rows)
    show_result(name)
    if name == "Unknown":
        note.config(text="")
        canvas.delete("all")
        info.config(text="None of these words are in the model's vocabulary, so it cannot judge.")
        animate(None, rows)
    else:
        note.config(text="Low confidence: the model is unsure about this one." if max(probs.values()) < 0.5 else "")
        if support:
            info.config(text=f"Words that pushed towards {name}: " + ", ".join(support))
        else:
            info.config(text="No single word stands out.")
        animate(probs, rows)
    return "break"  # stops Enter from adding a new line


def recolor(widget, mapping):
    for option in ("bg", "fg", "activebackground", "activeforeground", "highlightbackground",
                   "highlightcolor", "insertbackground"):
        try:
            value = str(widget.cget(option))
            if value in mapping:
                widget.config(**{option: mapping[value]})
        except tk.TclError:
            pass  # this widget does not have that option
    for child in widget.winfo_children():
        recolor(child, mapping)


def toggle_theme():
    old = THEMES[state["mode"]]
    state["mode"] = "light" if state["mode"] == "dark" else "dark"
    new = THEMES[state["mode"]]
    globals().update(new)
    COLORS.update({k: new[k] for k in COLORS})
    recolor(root, {old[k]: new[k] for k in KEYS})
    style_scrollbar()
    toggle.config(text="Light mode" if state["mode"] == "dark" else "Dark mode")
    if state["last"]:  # redraw the bars in the new colours
        if state["anim"]:
            root.after_cancel(state["anim"])
        probs, rows = state["last"]
        if probs:
            draw_bars(probs, 1)
        draw_words(rows, 1)


def clear():
    state["last"] = None
    if state["anim"]:
        root.after_cancel(state["anim"])
    show_placeholder()
    show_empty_result()
    note.config(text="")
    canvas.delete("all")
    wcanvas.delete("all")
    wcanvas.config(scrollregion=(0, 0, 0, 0))
    info.config(text="")
    root.focus_set()


button(buttons, "Predict", run, "ACCENT", "ACCENT_HOVER", "ON_ACCENT").pack(side="left", padx=(0, 8))
button(buttons, "Clear", clear, "BORDER", "CLEAR_HOVER", "INK").pack(side="left")

box.bind("<Return>", run)
box.bind("<FocusIn>", on_focus_in)
box.bind("<FocusOut>", on_focus_out)

show_placeholder()
show_empty_result()
root.mainloop()