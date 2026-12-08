# %% [markdown]
# # Lab 1.2 · Normalise Arabic requests and measure the change
#
# Day 1 · Session 2 (Arabic script, diacritics and normalisation) · 35 min. Added lab (beyond the catalog's lab
# list). AI tutor: an assistant may explain, not write your code.
#
# Citizens type the same word in several ways: with or without diacritics, with a stretched letter, with or
# without hamza, with Arabic-Indic or Western digits. You write the normaliser one rule at a time and measure what
# it changes in the Arabic requests.
#
# **Reference state.** `data/requests.jsonl` (the Arabic requests). Nothing from Lab 1.1.
#
# **Tasks**
# - [ ] 1 · Count the spellings of five frequent words (6')
# - [ ] 2 · Remove diacritics and tatweel; test (7')
# - [ ] 3 · Fold alef, ta marbuta and alef maqsura; map the digits (8')
# - [ ] 4 · Vocabulary and tokens before and after (7')
# - [ ] 5 · Duplicates found, and two merges that lose meaning (7')
# - [ ] ✱ Stretch · List three Gulf-dialect words the normaliser leaves different from their Modern Standard forms

# %%
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_URL = "https://github.com/SDAIAAcademy/dev-llm-202.git"
    if not Path("/content/dev-llm-202").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "/content/dev-llm-202"], check=True)
    os.chdir("/content/dev-llm-202/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("nlp_utils.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

from collections import Counter, defaultdict
import nlp_utils as U

AR = [r["text"] for r in U.load_requests() if r["lang"] == "ar"]
print(len(AR), "Arabic requests | quick:", U.QUICK)
print(AR[:3])

# %% [markdown]
# ## 1 · How many ways is one word written? (6')
#
# The cell groups the words of all Arabic requests by the form the course's finished normaliser gives them, and
# prints the five groups with the most different spellings. You build that normaliser yourself in tasks 2 and 3.

# %%
groups = defaultdict(Counter)
for text in AR:
    for w in text.split():
        w = w.strip(".,،:")
        groups[U.normalise(w)][w] += 1
top = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:5]
for key, forms in top:
    print(f"{key}: {len(forms)} spellings, e.g. {[f for f, _ in forms.most_common(4)]}")

# %% [markdown]
# 🔍 Which of these variants would a keyword search treat as different words? Which would a tokeniser cut differently?

# %% [markdown]
# ## 2 · Diacritics and tatweel (7')
#
# Diacritics are the marks U+064B to U+0652 (fathatan to sukun) and U+0670 (superscript alef). Tatweel, U+0640,
# only stretches a word.
#
# ✏️ **Exercise** · Write `strip_marks(text)`: remove both.

# %%
def strip_marks(text: str) -> str:
    # BEGIN SOLUTION
    marks = set("ًٌٍَُِّْٰـ")
    return "".join(ch for ch in text if ch not in marks)
    # END SOLUTION


# %%
try:
    U.check(strip_marks("الإنارة مطْفأة") == "الإنارة مطفأة", "sukun removed")
    U.check(strip_marks("الحـي") == "الحي", "tatweel removed")
    U.check(strip_marks("Street 412") == "Street 412", "English untouched")
except NotImplementedError:
    strip_marks = lambda t: "".join(ch for ch in t if ch not in "ًٌٍَُِّْٰـ")
    print("✏️ strip_marks() is not written yet: a reference version stands in")

# %% [markdown]
# ## 3 · Letters and digits (8')
#
# ✏️ **Exercise** · Write `fold_letters(text)`: أ إ آ ٱ become ا, ة becomes ه, ى becomes ي. Then write
# `map_digits(text)`: Arabic-Indic ٠ to ٩ (and the Persian forms ۰ to ۹) become 0 to 9. Then `my_normalise(text)`
# applies the three and collapses runs of spaces.

# %%
def fold_letters(text: str) -> str:
    # BEGIN SOLUTION
    return text.translate(str.maketrans("أإآٱةى", "ااااهي"))
    # END SOLUTION


def map_digits(text: str) -> str:
    # BEGIN SOLUTION
    return text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"))
    # END SOLUTION


def my_normalise(text: str) -> str:
    # BEGIN SOLUTION
    return " ".join(map_digits(fold_letters(strip_marks(text))).split())
    # END SOLUTION


# %%
try:
    U.check(fold_letters("الأمطار") == "الامطار", "hamza on alef folded")
    U.check(fold_letters("الحديقة") == "الحديقه", "ta marbuta folded")
    U.check(map_digits("شارع ٤١٢") == "شارع 412", "digits mapped")
    U.check(all(my_normalise(t) == U.normalise(t) for t in AR), "same as the course normaliser on every request")
except NotImplementedError:
    my_normalise = U.normalise
    print("✏️ not written yet: the course normaliser stands in")

# %% [markdown]
# ## 4 · What changes (7')
#
# ✏️ **Exercise** · Write `stats(texts)`: a dict with `vocab` (distinct words after stripping `.,،:`), `tokens`
# (total tokens of the course encoder's tokeniser, without `[CLS]`/`[SEP]`) and `texts` (how many texts).

# %%
TOK = U.load_tokenizer("bilingual")


def stats(texts: list[str]) -> dict:
    # BEGIN SOLUTION
    vocab = {w.strip(".,،:") for t in texts for w in t.split()}
    tokens = sum(len(e.ids) for e in TOK.encode_batch(texts, add_special_tokens=False))
    return {"vocab": len(vocab), "tokens": tokens, "texts": len(texts)}
    # END SOLUTION


# %%
try:
    BEFORE, AFTER = stats(AR), stats([my_normalise(t) for t in AR])
except NotImplementedError:
    BEFORE, AFTER = U.reference("D1_2_stats")["before"], U.reference("D1_2_stats")["after"]
print(f"{'':8} {'before':>8} {'after':>8}")
for k in ("vocab", "tokens"):
    print(f"{k:8} {BEFORE[k]:8d} {AFTER[k]:8d}   ({100 * (AFTER[k] - BEFORE[k]) / BEFORE[k]:+.1f}%)")

# %% [markdown]
# 🔍 The tokeniser was trained on normalised text. Which shrinks more, the vocabulary or the token count, and why?

# %% [markdown]
# ## 5 · Duplicates and what is lost (7')
#
# A citizen who sends the same request twice is one request. Exact matching finds a resubmission only when it is
# spelled the same way.
#
# ✏️ **Exercise** · Write `exact_duplicates(texts)`: how many texts repeat a text seen earlier in the list.

# %%
def exact_duplicates(texts: list[str]) -> int:
    # BEGIN SOLUTION
    return len(texts) - len(set(texts))
    # END SOLUTION


# %%
try:
    DUP = {"before": exact_duplicates(AR), "after": exact_duplicates([my_normalise(t) for t in AR])}
except NotImplementedError:
    DUP = U.reference("D1_2_duplicates")
print("exact duplicates:", DUP)
U.check(DUP["after"] >= DUP["before"], "normalising never hides a duplicate")

# %% [markdown]
# Folding also merges words that differ in meaning. Shadda is one of the marks you removed:

# %%
for a, b in [("مدرسة", "مدرّسة"), ("قدم", "قدّم")]:
    print(f"{a} and {b}: {'merged' if my_normalise(a) == my_normalise(b) else 'kept apart'}")

# %% [markdown]
# 🔍 The first pair is "school" and "female teacher"; the second "foot" (or "came") and "presented". Write in one line why the merge does no harm for routing requests, and name
# one task where it would.

# %%
U.save_json(U.artifacts("D1_2") / "normalise.json", {"before": BEFORE, "after": AFTER, "duplicates": DUP})

# %% [markdown]
# ## ✱ Stretch · Dialect is not spelling
#
# Find three Gulf-dialect words in the requests (try `طافي`, `الموية`, `خربانة`) whose Modern Standard counterpart
# (`مطفأ`, `الماء`, `معطلة`) the normaliser does not reach. Normalisation fixes spelling; dialect needs data.

# %% [markdown]
# ## Checkpoint
#
# 1. Why must the same normaliser run before training and before every prediction?
#    <details><summary>Answer</summary>The model learnt from normalised tokens; unnormalised input gives it pieces it rarely saw.</details>
# 2. Why map Arabic-Indic digits for this case in particular?
#    <details><summary>Answer</summary>Street, district and asset codes carry the numbers that search and extraction depend on.</details>
# 3. Name one thing normalisation cannot fix.
#    <details><summary>Answer</summary>Dialect vocabulary: a different word, not a different spelling of the same word.</details>
#
# **Carry forward.** Later labs call `U.normalise`, which does what your `my_normalise` does.
