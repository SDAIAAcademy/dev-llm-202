# %% [markdown]
# # Lab 2.4 · Route requests three ways and compare
#
# Day 2 · Session 4 (Labels, splits and leakage; fine-tuning an encoder) · 35 min. AI tutor: an assistant may
# explain, not write your code.
#
# The head of request intake asks one question: which router should the municipality run? You check that the split
# does not leak, fine-tune the course encoder, and put the classical baseline, the prompted model and the
# fine-tuned encoder in one table of per-class F1, latency and cost.
#
# **Reference state.** `data/requests.jsonl` with its split by citizen file, the course encoder in `data/encoder/`,
# and the course's own run of the Lab 2.3 prompt on the test split in `data/reference/D2_3_prompted.json`. The free
# endpoint's limit kept that run to part of the test split, departments taken in turn: the three routers are
# compared on the requests it covers. Nothing from earlier labs of today is needed.
#
# **Tasks**
# - [ ] 1 · Random against group split: measure the leak (7')
# - [ ] 2 · Fine-tune the encoder on the group split (10')
# - [ ] 3 · Score all three on the same test set (6')
# - [ ] 4 · Latency per request and cost per 1,000 (6')
# - [ ] 5 · One table and a recommendation (6')
# - [ ] ✱ Stretch · Find the class where the three routers disagree most and read five of its requests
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
import re
import statistics
from collections import Counter
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from transformers import BertForSequenceClassification
from transformers.utils import logging as hf_logging
import nlp_utils as U

hf_logging.set_verbosity_error()
TRAIN, TEST = U.load_requests("train"), U.load_requests("test")
print(len(TRAIN), "train,", len(TEST), "test | quick:", U.QUICK, "| variant:", U.VARIANT, "| device:", U.device())


def char_baseline(train_rows, test_rows):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform([U.normalise(r["text"]) for r in train_rows]),
                                                [r["label"] for r in train_rows])
    return vec, clf


def macro(rows, pred):
    """Macro F1 over the departments present in rows (a slice may lack a rare one)."""
    y = [r["label"] for r in rows]
    return U.r4(f1_score(y, pred, labels=[d for d in U.DEPTS if d in set(y)], average="macro", zero_division=0))


# %% [markdown]
# ## 1 · A split that leaks (7')
#
# Some citizens send the same request twice ("Again: ..."). If a random split puts one copy in training and the
# other in the test set, the test set grades memory. The supplied split keeps every request of a citizen file on
# one side. You compare the two inside the training split.
#
# ✏️ **Exercise** · Write `near_duplicates(train_rows, test_rows)`: how many test requests have a training request
# with the same text once the resubmission prefix (everything up to the first colon, when the text starts with
# one of the prefixes below) is removed and both are normalised.

# %%
PREFIXES = ("Again:", "Second request:", "مرة أخرى:", "مره اخرى:", "طلب ثان:", "مرة ثانية:", "مره ثانيه:",
            "للمرة الثانية:", "للمره الثانيه:")


def core(text: str) -> str:
    t = U.normalise(text)
    for p in PREFIXES:
        p = U.normalise(p)
        if t.startswith(p):
            return t[len(p):].strip()
    return t


def near_duplicates(train_rows, test_rows) -> int:
    # BEGIN SOLUTION
    seen = {core(r["text"]) for r in train_rows}
    return sum(core(r["text"]) in seen for r in test_rows)
    # END SOLUTION


# %%
rng = random.Random(U.seed(3))
pool = TRAIN[:]
rng.shuffle(pool)
cut = int(0.8 * len(pool))
rand_tr, rand_te = pool[:cut], pool[cut:]
files = sorted({r["file"] for r in TRAIN})
rng.shuffle(files)
held = set(files[: len(files) // 5])
grp_tr, grp_te = [r for r in TRAIN if r["file"] not in held], [r for r in TRAIN if r["file"] in held]
try:
    LEAK = {"random": near_duplicates(rand_tr, rand_te), "group": near_duplicates(grp_tr, grp_te)}
except NotImplementedError:
    LEAK = {"random": None, "group": None}
    print("✏️ near_duplicates() is not written yet")
F1_SPLIT = {}
for name, (a, b) in {"random": (rand_tr, rand_te), "group": (grp_tr, grp_te)}.items():
    vec, clf = char_baseline(a, b)
    F1_SPLIT[name] = macro(b, list(clf.predict(vec.transform([U.normalise(r["text"]) for r in b]))))
print("test requests with a near-duplicate in training:", LEAK)
print("character baseline macro F1 on each split:", F1_SPLIT)

# %% [markdown]
# 🔍 Compare the two gaps: in the duplicate count and in F1. Both belong in your note, with one sentence on what
# each would look like on a dataset with many more resubmissions.

# %% [markdown]
# ## 2 · Fine-tune the encoder (10')
#
# A sequence-classification head (one linear layer on the `[CLS]` vector) goes on top of the course encoder, and
# every weight is trained: full fine-tuning.
#
# ✏️ **Exercise** · Write `train_router(rows, epochs)`: load `BertForSequenceClassification.from_pretrained(
# U.ENCODER_DIR, num_labels=8)`, train it with `AdamW(lr=3e-4)` in shuffled batches of 32 normalised texts
# (`TOK(..., padding=True, truncation=True, return_tensors="pt")`, labels as indexes of `U.DEPTS`), and return the
# model in evaluation mode. Print the loss of each epoch.

# %%
TOK = U.hf_tokenizer()
EPOCHS = U.pick(4, 2)


def train_router(rows, epochs: int):
    # BEGIN SOLUTION
    U.set_seed(7)
    model = BertForSequenceClassification.from_pretrained(str(U.ENCODER_DIR), num_labels=8, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    texts = [U.normalise(r["text"]) for r in rows]
    labels = torch.tensor([U.DEPTS.index(r["label"]) for r in rows])
    model.train()
    for ep in range(epochs):
        perm, total = torch.randperm(len(texts)), 0.0
        for i in range(0, len(texts), 32):
            b = perm[i:i + 32]
            enc = TOK([texts[j] for j in b], padding=True, truncation=True, return_tensors="pt")
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], labels=labels[b])
            opt.zero_grad()
            out.loss.backward()
            opt.step()
            total += out.loss.item() * len(b)
        print(f"epoch {ep + 1}: mean loss {total / len(texts):.3f}")
    return model.eval()
    # END SOLUTION


def predict(model, texts: list[str]) -> list[str]:
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 128):
            enc = TOK([U.normalise(t) for t in texts[i:i + 128]], padding=True, truncation=True, return_tensors="pt")
            out += model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.argmax(-1).tolist()
    return [U.DEPTS[i] for i in out]


# %%
with U.Timer() as t:
    try:
        ROUTER = train_router(TRAIN, EPOCHS)
    except NotImplementedError:
        ROUTER = None
        print("✏️ train_router() is not written yet: the encoder row uses the course's supplied checkpoint")
print(f"training took {t.ms / 1000:.0f} s on this machine (machine dependent)")
if ROUTER is None:
    ROUTER = BertForSequenceClassification.from_pretrained(str(U.DATA / "checkpoints" / "router"), dtype=torch.float32).eval()

# %% [markdown]
# ## 3 · Three routers, one test set (6')

# %%
ref_file = U.REFERENCE_DIR / "D2_3_prompted.json"
by_id = {x["id"]: x for x in U.reference("D2_3_prompted")["runs"]} if ref_file.exists() else {}
SUB = [r for r in TEST if r["id"] in by_id] or TEST
vec, clf = char_baseline(TRAIN, TEST)
PRED = {"baseline (TF-IDF characters)": list(clf.predict(vec.transform([U.normalise(r["text"]) for r in SUB])))}
if by_id:
    PRED["prompted model (zero-shot)"] = [by_id[r["id"]]["pred"] for r in SUB]
    PROMPT_SOURCES = sorted({by_id[r["id"]]["model"] for r in SUB})
else:
    PROMPT_SOURCES = []
    print("no course run of the prompted model in data/reference/: two routers only")
PRED["fine-tuned encoder"] = predict(ROUTER, [r["text"] for r in SUB])
print(f"compared on {len(SUB)} of {len(TEST)} test requests:", dict(sorted(Counter(r["label"] for r in SUB).items())))
print("prompted model:", PROMPT_SOURCES)

# %% [markdown]
# ✏️ **Exercise** · Write `scores(rows, pred)`: a dict with the F1 of each department (order of `U.DEPTS`), the
# macro F1, and the macro F1 for `en`, `msa`, `gulf`, and for the `direct` and `indirect` phrasings (use `macro()`).

# %%
def scores(rows: list[dict], pred: list[str]) -> dict:
    # BEGIN SOLUTION
    y = [r["label"] for r in rows]
    per = f1_score(y, pred, labels=U.DEPTS, average=None, zero_division=0)
    out = {d: U.r4(v) for d, v in zip(U.DEPTS, per)}
    out["macro"] = macro(rows, pred)
    for key, vals in (("variety", ("en", "msa", "gulf")), ("phrasing", ("direct", "indirect"))):
        for v in vals:
            idx = [i for i, r in enumerate(rows) if r[key] == v]
            out[v] = macro([rows[i] for i in idx], [pred[i] for i in idx])
    return out
    # END SOLUTION


# %%
try:
    SCORES = {k: scores(SUB, v) for k, v in PRED.items()}
except NotImplementedError:
    SCORES = {k: {"macro": macro(SUB, v)} for k, v in PRED.items()}
    print("✏️ scores() is not written yet: macro F1 only")

# %% [markdown]
# ## 4 · Latency and cost (6')
#
# ✏️ **Exercise** · Write `median_ms(route_one, texts)`: call `route_one(text)` once per text (one request at a
# time, as the service will) and return the median time in milliseconds.

# %%
def median_ms(route_one, texts: list[str]) -> float:
    # BEGIN SOLUTION
    times = []
    for t in texts:
        with U.Timer() as tm:
            route_one(t)
        times.append(tm.ms)
    return statistics.median(times)
    # END SOLUTION


# %%
probe = [r["text"] for r in TEST[: U.pick(100, 30)]]
LAT = {}
try:
    LAT["baseline (TF-IDF characters)"] = median_ms(lambda t: clf.predict(vec.transform([U.normalise(t)])), probe)
    LAT["fine-tuned encoder"] = median_ms(lambda t: predict(ROUTER, [t]), probe)
except NotImplementedError:
    print("✏️ median_ms() is not written yet")
hosted = [by_id[r["id"]] for r in SUB if r["id"] in by_id and by_id[r["id"]]["prompt_tokens"]]
if hosted:
    LAT["prompted model (zero-shot)"] = statistics.median(x["ms"] for x in hosted)
    TOKENS = statistics.mean(x["prompt_tokens"] + x["completion_tokens"] for x in hosted)
else:
    TOKENS = None
COST = {"baseline (TF-IDF characters)": "", "fine-tuned encoder": "",
        "prompted model (zero-shot)": (f"{TOKENS * 1000:,.0f} tokens; free tier, no charge in the course run"
                                        if TOKENS else "stand-in: no tokens")}

# %% [markdown]
# ## 5 · One table (6')

# %%
print(f"{'router':<30}{'macro':>7}{'en':>6}{'msa':>6}{'gulf':>6}{'indir.':>7}{'ms/req':>9}  per 1,000 requests")
for k in PRED:
    s, ms = SCORES[k], LAT.get(k)
    cpu = f"{ms:.1f} s of processor time" if ms is not None and k != "prompted model (zero-shot)" else ""
    print(f"{k:<30}{s['macro']:7.3f}{s.get('en', 0):6.2f}{s.get('msa', 0):6.2f}{s.get('gulf', 0):6.2f}"
          f"{s.get('indirect', 0):7.2f}{(ms or 0):9.1f}  {cpu}{COST[k]}")
print("\nper class F1:")
print(f"{'router':<30}" + "".join(f"{d:>7}" for d in U.DEPTS))
for k in PRED:
    print(f"{k:<30}" + "".join(f"{SCORES[k].get(d, 0):7.2f}" for d in U.DEPTS))
print("\nTimes are medians of one request at a time on this machine (local) or of the original network calls "
      "(prompted); both move with load. Processor seconds per 1,000 requests equal the milliseconds per request.")
U.save_json(U.artifacts("D2_4") / "three_ways.json", {"variant": U.VARIANT, "leak": LEAK, "f1_by_split": F1_SPLIT,
                                                      "scores": SCORES, "median_ms": {k: U.r4(v) for k, v in LAT.items()},
                                                      "prompted_sources": PROMPT_SOURCES})

# %% [markdown]
# 🔍 Write your recommendation in two sentences: which router for which requests, and what you would measure next.
# A cheaper router that is good enough on the frequent departments can hand the rest to a better one.

# %% [markdown]
# ## ✱ Stretch · Where the routers disagree
#
# Find the department where the three per-class F1 values spread the most, print five of its test requests with the
# three predictions, and say which router you would trust for it.

# %% [markdown]
# ## Checkpoint
#
# 1. The random split shows more near-duplicates than the group split. Which score do you report, and why?
#    <details><summary>Answer</summary>The group split's: in use, requests come from citizens whose requests were not in training.</details>
# 2. The training split holds no indirect phrasings. Where does that show in your table, and what would fix it?
#    <details><summary>Answer</summary>In the indirect column of the two trained routers; labelled indirect requests, or a model with broader pretraining.</details>
# 3. Why is the prompted model's latency not comparable with the others' as it stands?
#    <details><summary>Answer</summary>It includes the network and a shared endpoint's queue, measured on another day; the local ones are processor time here.</details>
#
# **Carry forward.** `artifacts/D2_4/three_ways.json`. Day 3 starts from the supplied checkpoints, not from this run.

# %% [markdown]
# ## Lab note (graded)
#
# Copy `lab_note_template.md` and fill it for Lab 2.4: your variant, the leak count and the two F1 values of task 1,
# the table of task 5, and your recommendation with the one number that decided it.
