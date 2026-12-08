# %% [markdown]
# # Lab 1.1 · Compare token counts of three tokenisers on parallel text
#
# Day 1 · Session 1 (Subword tokenisers) · 35 min. **AI off**: no assistant in this lab, by the course's AI policy.
#
# The municipality's intake will pay for, and wait on, every token. You count the tokens that three tokenisers give
# for 50 requests that say the same thing in English, Modern Standard Arabic and Gulf dialect, and turn the gap
# into a cost ratio.
#
# **Reference state.** `data/parallel.jsonl` (50 triples), `data/tokenizers/en_only.json` (a byte-pair tokeniser
# trained on English requests only), `data/encoder/tokenizer.json` (the course encoder's, trained on English and
# Modern Standard Arabic). The third tokeniser is plain UTF-8 bytes. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Tokenise two requests by hand from the merge list, AI off (7')
# - [ ] 2 · Count tokens for 50 parallel triples with three tokenisers (8')
# - [ ] 3 · Tokens per word by tokeniser and variety (7')
# - [ ] 4 · Turn the token gap into a cost ratio for 10,000 requests (6')
# - [ ] 5 · Find the words split worst and say why (7')
# - [ ] ✱ Stretch · Train a fourth tokeniser on Arabic only and place it in the table
#
# **Graded lab.** Your lab note (end of this notebook) is marked. Run with your own `DLL_VARIANT`.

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

import random
import nlp_utils as U

# The course tokenisers were trained on normalised text (Lab 1.2 builds the normaliser), so the triples are
# normalised first: otherwise letters such as ة would come out as [UNK] and hide the real cost.
PAR = [{**p, **{v: U.normalise(p[v]) for v in ("en", "msa", "gulf")}} for p in U.load_parallel()]
TOK = {"en_only": U.load_tokenizer("en_only"), "bilingual": U.load_tokenizer("bilingual")}
print(len(PAR), "triples | quick:", U.QUICK, "| variant:", U.VARIANT)
print(PAR[0]["en"], "|", PAR[0]["msa"], "|", PAR[0]["gulf"], sep="\n")

# %% [markdown]
# ## 1 · Tokenise two words by hand (7')
#
# A byte-pair tokeniser starts from single characters and applies its learnt merges **in the order it learnt
# them**. The cell below prints, for two words (a misspelt English word and a Gulf-dialect word from the
# requests), the merges of the bilingual tokeniser that can apply to them, in rank order. On paper, apply them one at a time and write the pieces you end with. Then type your answer into
# `my_pieces()` and run the comparison.

# %%
import json

_model = json.loads(TOK["bilingual"].to_str())["model"]
MERGES = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in _model["merges"]]
# a misspelt English word and a Gulf-dialect word from the requests: whole words the tokeniser never learnt
WORD_SETS = [("watsed", "الزفلت"), ("brkoen", "الصبح"), ("Makret", "اغراض"), ("rbuble", "الدنيا"), ("bkaery", "شغاله")]
WORDS = WORD_SETS[U.VARIANT % len(WORD_SETS)]


def merges_for(word):
    """The merges whose two parts both occur somewhere in the word, in rank order."""
    out = []
    for rank, (a, b) in enumerate(MERGES):
        if a in word and b in word and (a + b) in word:
            out.append((rank, a, b))
    return out


for w in WORDS:
    print(f"\n{w}: start from the characters {list(w)}")
    for rank, a, b in merges_for(w)[:25]:
        print(f"  rank {rank:4d}: {a} + {b}")

# %% [markdown]
# ✏️ **Exercise** · Write the pieces you reached by hand for each word, in order.

# %%
def my_pieces() -> dict:
    """Return {word: [piece, piece, ...]} for the two words, typed from your paper."""
    # BEGIN SOLUTION
    # (the solution notebook shows the tokeniser's own pieces; yours come from paper)
    return {w: TOK["bilingual"].encode(w, add_special_tokens=False).tokens for w in WORDS}
    # END SOLUTION

# %%
# Compare with the tokeniser itself (it is the instrument, not an answer key: you wrote yours first)
try:
    MINE = my_pieces()
    for w in WORDS:
        real = TOK["bilingual"].encode(w, add_special_tokens=False).tokens
        print(f"{w}: by hand {MINE.get(w)} | tokeniser {real} | "
              f"{'same' if MINE.get(w) == real else 'DIFFERENT: find the merge you skipped'}")
except NotImplementedError:
    print("✏️ my_pieces() is not written yet: do it on paper first, then type it in")

# %% [markdown]
# ## 2 · Count tokens with three tokenisers (8')
#
# ✏️ **Exercise** · Write `count_tokens(name, text)`: for `"en_only"` and `"bilingual"` the number of tokens
# without the `[CLS]` and `[SEP]` markers; for `"bytes"` the number of UTF-8 bytes.

# %%
def count_tokens(name: str, text: str) -> int:
    # BEGIN SOLUTION
    if name == "bytes":
        return len(text.encode("utf-8"))
    return len(TOK[name].encode(text, add_special_tokens=False).ids)
    # END SOLUTION


# %%
# Check, with a safety net: the cells below still run when the exercise is not done yet
NAMES, VARIETIES = ["en_only", "bilingual", "bytes"], ["en", "msa", "gulf"]
try:
    counts = {n: {v: [count_tokens(n, p[v]) for p in PAR] for v in VARIETIES} for n in NAMES}
    U.check(counts["bytes"]["en"][0] == len(PAR[0]["en"].encode("utf-8")), "bytes counted as UTF-8 bytes")
    U.check(all(c > 0 for n in NAMES for v in VARIETIES for c in counts[n][v]), "every text has tokens")
except NotImplementedError:
    counts = U.reference("D1_1_counts")
    print("✏️ count_tokens() is not written yet: reference counts loaded")

print(f"{'tokeniser':<10} {'en':>6} {'msa':>6} {'gulf':>6}   (mean tokens per request)")
for n in NAMES:
    print(f"{n:<10} " + " ".join(f"{sum(counts[n][v]) / len(PAR):6.1f}" for v in VARIETIES))

# %% [markdown]
# ## 3 · Tokens per word (7')
#
# Requests differ in length, so compare **fertility**: tokens per whitespace-separated word.
#
# ✏️ **Exercise** · Write `fertility(name, variety)`: total tokens over total words for that tokeniser and variety.

# %%
def fertility(name: str, variety: str) -> float:
    # BEGIN SOLUTION
    words = sum(len(p[variety].split()) for p in PAR)
    return sum(counts[name][variety]) / words
    # END SOLUTION


# %%
try:
    FERT = {n: {v: U.r4(fertility(n, v)) for v in VARIETIES} for n in NAMES}
except NotImplementedError:
    FERT = U.reference("D1_1_fertility")
    print("✏️ fertility() is not written yet: reference values loaded")
print(f"{'tokeniser':<10} {'en':>6} {'msa':>6} {'gulf':>6}   (tokens per word)")
for n in NAMES:
    print(f"{n:<10} " + " ".join(f"{FERT[n][v]:6.2f}" for v in VARIETIES))
U.check(FERT["en_only"]["msa"] > FERT["bilingual"]["msa"], "the English-only tokeniser cuts Arabic into more pieces")

# %% [markdown]
# 🔍 **Look at** the Gulf column of the bilingual tokeniser. It was trained on English and Modern Standard Arabic
# only. Where does Gulf dialect sit between the two?

# %% [markdown]
# ## 4 · From tokens to cost (6')
#
# A hosted model bills per token, and a context window is counted in tokens, so the ratio of token counts is the
# ratio of cost and of the room left in the window. It does not depend on the price.
#
# ✏️ **Exercise** · Write `cost_ratio(name, variety)`: tokens for 10,000 requests in that variety over tokens for
# 10,000 English requests, with the mean tokens per request from task 2.

# %%
def cost_ratio(name: str, variety: str) -> float:
    # BEGIN SOLUTION
    per = lambda v: sum(counts[name][v]) / len(PAR)
    return (10_000 * per(variety)) / (10_000 * per("en"))
    # END SOLUTION


# %%
try:
    RATIO = {n: {v: U.r4(cost_ratio(n, v)) for v in ("msa", "gulf")} for n in ("en_only", "bilingual")}
except NotImplementedError:
    RATIO = U.reference("D1_1_ratio")
for n, r in RATIO.items():
    print(f"{n:<10} Arabic costs {r['msa']:.2f}x English (Modern Standard), {r['gulf']:.2f}x (Gulf)")

# %% [markdown]
# ## 5 · The words split worst (7')
#
# ✏️ **Exercise** · Return the ten Arabic words (from the `msa` and `gulf` texts) that the **bilingual** tokeniser
# cuts into the most pieces, as `(word, pieces)` pairs, most pieces first; break ties by the word.

# %%
def worst_words(k: int = 10) -> list[tuple[str, int]]:
    # BEGIN SOLUTION
    words = {w.strip(".,،") for p in PAR for v in ("msa", "gulf") for w in p[v].split()}
    scored = [(w, len(TOK["bilingual"].encode(w, add_special_tokens=False).ids)) for w in words if w]
    return sorted(scored, key=lambda x: (-x[1], x[0]))[:k]
    # END SOLUTION


# %%
try:
    WORST = worst_words()
except NotImplementedError:
    WORST = [tuple(x) for x in U.reference("D1_1_worst")]
for w, n in WORST:
    print(f"{n} pieces: {w} -> {TOK['bilingual'].encode(w, add_special_tokens=False).tokens}")

# %% [markdown]
# 🔍 For two of these words, write in your lab note **why** they split: a dialect word the tokeniser never saw, a
# number, a rare form of a frequent word, or a word glued to a prefix (و, ب, ال).

# %%
out = U.artifacts("D1_1")
U.save_json(out / "tokens.json", {"variant": U.VARIANT, "fertility": FERT, "cost_ratio": RATIO, "worst": WORST})
print("saved", (out / "tokens.json").relative_to(U.LABS).as_posix())

# %% [markdown]
# ## ✱ Stretch · An Arabic-only tokeniser
#
# Train a byte-pair tokeniser of 4,000 entries on the Arabic texts of `data/requests.jsonl` (the `tokenizers`
# library: `models.BPE`, `trainers.BpeTrainer`) and add a fourth row to the table of task 3. What happens to its
# English fertility?

# %% [markdown]
# ## Checkpoint
#
# 1. Why is the bytes tokeniser never "unknown" for any text?
#    <details><summary>Answer</summary>Every text is a sequence of bytes, so 256 symbols cover everything; the price is many tokens per word.</details>
# 2. A request costs 1.9 times more in Arabic than in English under one tokeniser. Does a cheaper per-token price fix that?
#    <details><summary>Answer</summary>No: the ratio stays, and the Arabic request also fills more of the context window.</details>
# 3. Why does the bilingual tokeniser do worse on Gulf dialect than on Modern Standard Arabic?
#    <details><summary>Answer</summary>Its merges were learnt from English and Modern Standard Arabic only; dialect words were not frequent in that text.</details>
#
# **Carry forward.** `artifacts/D1_1/tokens.json` (fertility, cost ratios and worst words of your variant).

# %% [markdown]
# ## Lab note (graded)
#
# Copy `lab_note_template.md` and fill it for Lab 1.1: your variant, the table of task 3, the two cost ratios of
# task 4, and two worst-split words with the cause of each. Written by you, without AI.
