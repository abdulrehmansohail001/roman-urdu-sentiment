from collections import Counter

from clean import tokenize

# hand-made spelling variants -> one standard form (extend this from your own data)
VARIANTS = {
    "nhi": "nahi", "nahin": "nahi", "nahee": "nahi", "nai": "nahi",
    "achha": "acha", "accha": "acha", "acchha": "acha", "achaa": "acha",
    "achhi": "achi", "acchi": "achi", "achii": "achi",
    "kay": "ke", "ky": "ke", "k": "ke",
    "kr": "kar", "kro": "karo", "krna": "karna", "krta": "karta", "krti": "karti",
    "hy": "hai", "hay": "hai", "he": "hai",
    "yh": "ye", "yeh": "ye", "woh": "wo",
    "bi": "bhi", "bhe": "bhi",
    "bohot": "bohat", "bahut": "bohat", "buhat": "bohat", "bhut": "bohat",
    "zyada": "zyada", "ziada": "zyada", "zyadah": "zyada",
    "aap": "ap", "mjhe": "mujhe", "mjh": "mujh",
    "lakin": "lekin", "laken": "lekin", "magar": "lekin",
    "sahee": "sahi", "sb": "sab",
    "pls": "plz", "please": "plz",
}


def edit_distance(a, b):
    """Smallest number of single-letter inserts, deletes or changes to turn a into b."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class Normalizer:
    def __init__(self, use_dict=True, use_edit=False, rare=5, frequent=30):
        self.use_dict = use_dict
        self.use_edit = use_edit
        self.rare = rare          # words seen fewer times than this may be merged
        self.frequent = frequent  # words seen at least this often are merge targets
        self.edit_map = {}

    def _base(self, text):
        words = tokenize(text)
        if self.use_dict:
            words = [VARIANTS.get(w, w) for w in words]
        return words

    def fit(self, texts):
        """Learn merges from training text only."""
        self.edit_map = {}
        if not self.use_edit:
            return self
        counts = Counter(w for t in texts for w in self._base(t))
        targets = [w for w, c in counts.items() if c >= self.frequent and len(w) >= 4]
        for w, c in counts.items():
            if c >= self.rare or len(w) < 4:
                continue
            best = None
            for f in targets:
                if f[0] == w[0] and abs(len(f) - len(w)) <= 1 and edit_distance(w, f) <= 1:
                    if best is None or counts[f] > counts[best]:
                        best = f
            if best:
                self.edit_map[w] = best
        return self

    def __call__(self, text):
        return [self.edit_map.get(w, w) for w in self._base(text)]


if __name__ == "__main__":
    print(edit_distance("achha", "acha"), edit_distance("nahi", "nahin"), edit_distance("kar", "kal"))