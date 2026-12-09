# %% [markdown]
# # Lab 2.2 · Baselines before any model
#
# Day 2 · Session 2 (Baselines first, and the heads on top) · 35 min. Added lab (beyond the catalog's lab list).
# AI tutor: an assistant may explain, not write your code.
#
# Before a prompted model or a fine-tuned encoder, find out how far cheap methods go. You route the test requests
# with a majority rule, keyword rules, and TF-IDF with logistic regression, and report F1 per department and per
# language.
#
# **Reference state.** `data/requests.jsonl` with its supplied split (by citizen file): 1,405 train, 189 dev,
# 406 test. Nothing from Day 1.
#
# **Tasks**
# - [ ] 1 · Majority class and its F1 (5')
# - [ ] 2 · Keyword rules in two languages (8')
# - [ ] 3 · TF-IDF on words and on character n-grams (9')
# - [ ] 4 · Per-class and per-language F1 (7')
# - [ ] 5 · Read the confusion matrix (6')
# - [ ] ✱ Stretch · Find training requests whose label disagrees with their text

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

from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
import nlp_utils as U

TRAIN, TEST = U.load_requests("train"), U.load_requests("test")
Xtr, ytr = [U.normalise(r["text"]) for r in TRAIN], [r["label"] for r in TRAIN]
Xte, yte = [U.normalise(r["text"]) for r in TEST], [r["label"] for r in TEST]
print(len(TRAIN), "train,", len(TEST), "test | labels:", Counter(ytr).most_common())


def macro(y_true, y_pred):
    """Macro F1 over the departments present in y_true (a slice may lack a rare one)."""
    present = [d for d in U.DEPTS if d in set(y_true)]
    return U.r4(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))


# %% [markdown]
# ## 1 · The majority class (5')
#
# ✏️ **Exercise** · Write `majority(train_labels, n)`: predict the most frequent training label n times.

# %%
def majority(train_labels: list[str], n: int) -> list[str]:
    # BEGIN SOLUTION
    return [Counter(train_labels).most_common(1)[0][0]] * n
    # END SOLUTION


# %%
RESULTS = {}
try:
    RESULTS["majority"] = majority(ytr, len(yte))
except NotImplementedError:
    RESULTS["majority"] = [Counter(ytr).most_common(1)[0][0]] * len(yte)
print("majority macro F1:", macro(yte, RESULTS["majority"]), "| accuracy:",
      round(sum(a == b for a, b in zip(yte, RESULTS["majority"])) / len(yte), 3))

# %% [markdown]
# 🔍 Accuracy and macro F1 disagree a lot here. Which one tells the dispatcher of the rarest department the truth?

# %% [markdown]
# ## 2 · Keyword rules (8')
#
# ✏️ **Exercise** · Fill `RULES`: for each department a few words in English and in Arabic (normalised: plain alef,
# ha for ta marbuta). `keywords(text)` returns the first department whose word occurs in the lower-cased text, and
# the majority label when none does. Look at ten training requests first; do not look at the test set.

# %%
def keywords(text: str) -> str:
    # BEGIN SOLUTION
    RULES = {
        "FOOD": ["restaurant", "expired", "cockroach", "bakery", "مطعم", "منتهي", "صراصير", "مخبز", "البقاله"],
        "BUILD": ["construction", "permit", "wall", "debris", "بناء", "رخصه", "ترخيص", "جدار"],
        "SIGNS": ["signal", "stop sign", "crossing", "اشاره", "قف", "المشاه"],
        "LIGHT": ["light", "lamp", "الاناره", "مصباح", "لمبه", "اللمبات", "الانوار"],
        "DRAIN": ["drain", "flood", "manhole", "rain", "تصريف", "الامطار", "المطر", "البالوعه", "المنهول", "التفتيش"],
        "PARKS": ["tree", "sprinkler", "swing", "playground", "شجره", "رشاشات", "ملعب", "المرجيحه"],
        "WASTE": ["waste", "rubbish", "bin", "dumped", "smell", "النفايات", "الحاويه", "الحاويات", "الزباله", "اثاث", "عفش", "رائحه", "ريحه"],
        "ROADS": ["pothole", "asphalt", "road", "pavement", "حفره", "الاسفلت", "الزفلت", "الرصيف"],
    }
    t = text.lower()
    for dept, words in RULES.items():
        if any(w in t for w in words):
            return dept
    return Counter(ytr).most_common(1)[0][0]
    # END SOLUTION


# %%
try:
    RESULTS["keywords"] = [keywords(t) for t in Xte]
    print("keyword rules macro F1:", macro(yte, RESULTS["keywords"]))
except NotImplementedError:
    print("✏️ keywords() is not written yet: this row stays out of the table")

# %% [markdown]
# ## 3 · TF-IDF and logistic regression (9')
#
# ✏️ **Exercise** · Write `tfidf_router(analyzer, ngram_range)`: fit `TfidfVectorizer(analyzer=..., ngram_range=...,
# min_df=2, sublinear_tf=True)` and `LogisticRegression(max_iter=2000)` on the training set, and return the
# predictions for the test set. Run it for words (1, 2) and for character groups `char_wb` (2, 4).

# %%
def tfidf_router(analyzer: str, ngram_range: tuple) -> list[str]:
    # BEGIN SOLUTION
    vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, min_df=2, sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr), ytr)
    return list(clf.predict(vec.transform(Xte)))
    # END SOLUTION


# %%
try:
    with U.Timer() as t:
        RESULTS["tfidf words"] = tfidf_router("word", (1, 2))
        RESULTS["tfidf characters"] = tfidf_router("char_wb", (2, 4))
    print(f"both fitted and applied in {t.ms / 1000:.1f} s on this machine")
except NotImplementedError:
    for k, v in U.reference("D2_2_predictions").items():
        RESULTS[k] = v
    print("✏️ tfidf_router() is not written yet: reference predictions loaded")
for k in RESULTS:
    print(f"{k:<18} macro F1 {macro(yte, RESULTS[k]):.3f}")

# %% [markdown]
# ## 4 · By class and by language (7')
#
# ✏️ **Exercise** · Write `breakdown(pred)`: a dict with the F1 of each department (`f1_score(..., average=None)`
# in the order of `U.DEPTS`) and the macro F1 for English, for Modern Standard Arabic and for Gulf dialect.

# %%
def breakdown(pred: list[str]) -> dict:
    # BEGIN SOLUTION
    per = f1_score(yte, pred, labels=U.DEPTS, average=None, zero_division=0)
    out = {d: U.r4(v) for d, v in zip(U.DEPTS, per)}
    for v in ("en", "msa", "gulf"):
        idx = [i for i, r in enumerate(TEST) if r["variety"] == v]
        out[v] = macro([yte[i] for i in idx], [pred[i] for i in idx])
    return out
    # END SOLUTION


# %%
try:
    TABLE = {k: breakdown(v) for k, v in RESULTS.items()}
except NotImplementedError:
    TABLE = U.reference("D2_2_table")
cols = U.DEPTS + ["en", "msa", "gulf"]
print(f"{'router':<18}" + "".join(f"{c:>7}" for c in cols))
for k, row in TABLE.items():
    print(f"{k:<18}" + "".join(f"{row[c]:7.2f}" for c in cols))

# %% [markdown]
# ## 5 · The confusion matrix (6')
#
# Rows are the true department, columns the predicted one.

# %%
best = max(RESULTS, key=lambda k: macro(yte, RESULTS[k]))
cm = confusion_matrix(yte, RESULTS[best], labels=U.DEPTS)
print("best:", best)
print(" " * 7 + "".join(f"{d[:5]:>6}" for d in U.DEPTS))
for d, row in zip(U.DEPTS, cm):
    print(f"{d:<7}" + "".join(f"{v:6d}" for v in row))
pairs = sorted(((cm[i, j], U.DEPTS[i], U.DEPTS[j]) for i in range(8) for j in range(8) if i != j), reverse=True)[:3]
print("most frequent confusions:", [(int(n), f"{a} -> {b}") for n, a, b in pairs])
U.save_json(U.artifacts("D2_2") / "baselines.json", {"macro_f1": {k: macro(yte, v) for k, v in RESULTS.items()}, "table": TABLE})

# %% [markdown]
# 🔍 Read three test requests of the most frequent confusion. Is the model wrong, or is the request truly between
# two departments (a manhole cover missing on a road; debris left after construction)?

# %% [markdown]
# ## ✱ Stretch · Labels that disagree with the text
#
# Use `cross_val_predict` (5 folds) with the character model on the training set and list the training requests
# whose label differs from the prediction with a probability above 0.9. How many look like filing errors?

# %% [markdown]
# ## Checkpoint
#
# 1. The majority baseline has accuracy near 0.2 and macro F1 near 0.04 here. Why so different?
#    <details><summary>Answer</summary>It is right for one class and scores zero F1 on the seven others; macro F1 averages over classes.</details>
# 2. Why can character groups beat words on Arabic requests?
#    <details><summary>Answer</summary>Prefixes such as ال, و and ب glue to words; character groups still share most of the word.</details>
# 3. What does a token-classification head output that a sequence-classification head does not?
#    <details><summary>Answer</summary>One label per token instead of one label per text, which is what entity extraction needs.</details>
#
# **Carry forward.** `artifacts/D2_2/baselines.json`. Lab 2.4 recomputes the character baseline itself.
