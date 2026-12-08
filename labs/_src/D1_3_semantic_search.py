# %% [markdown]
# # Lab 1.3 · Build and score semantic search over 2,000 requests
#
# Day 1 · Session 3 (Embeddings, vector indexes and semantic search) · 35 min. AI tutor: an assistant may explain,
# not write your code.
#
# A dispatcher reading a new request wants the earlier requests about the same incident: several citizens report
# one broken lamp. You embed the 2,000 requests with two models, index them, run 50 labelled queries and measure
# recall at ten per model and per language.
#
# **Reference state.** `data/requests.jsonl`, `data/queries.jsonl` (each query lists the requests of its incident
# in `relevant`), the course encoder in `data/encoder/`. Nothing from Labs 1.1 or 1.2.
#
# **Tasks**
# - [ ] 1 · Model A: TF-IDF reduced to 128 dimensions (6')
# - [ ] 2 · Model B: the course encoder, mean-pooled (6')
# - [ ] 3 · Index both with FAISS and search (6')
# - [ ] 4 · Recall at ten per model and language (10')
# - [ ] 5 · Read three misses and name the cause (7')
# - [ ] ✱ Stretch · Swap the exact index for an approximate one and measure what recall it loses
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
import numpy as np
import faiss
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
import nlp_utils as U

DOCS = U.load_requests()
QUERIES = U.load_queries()
DOC_TEXT = [U.normalise(r["text"]) for r in DOCS]
Q_TEXT = [U.normalise(q["text"]) for q in QUERIES]
IDS = [r["id"] for r in DOCS]
print(len(DOCS), "requests,", len(QUERIES), "queries | quick:", U.QUICK, "| variant:", U.VARIANT)
print(QUERIES[0]["text"], "->", QUERIES[0]["relevant"])

# %% [markdown]
# ## 1 · Model A: a count-based embedding (6')
#
# TF-IDF over character groups of 2 to 4 letters gives a long sparse vector per request. Truncated SVD compresses it
# to 128 dense numbers: a classic embedding learnt from this corpus alone.
#
# ✏️ **Exercise** · Write `embed_a(docs, queries)`: fit `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
# min_df=2)` and `TruncatedSVD(128, random_state=0)` on the documents only, transform both, and return two float32
# arrays scaled to unit length.

# %%
def embed_a(docs: list[str], queries: list[str]):
    # BEGIN SOLUTION
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)
    svd = TruncatedSVD(128, random_state=0)
    d = svd.fit_transform(vec.fit_transform(docs))
    q = svd.transform(vec.transform(queries))
    unit = lambda m: (m / np.linalg.norm(m, axis=1, keepdims=True).clip(1e-9)).astype("float32")
    return unit(d), unit(q)
    # END SOLUTION


# %%
try:
    A_DOC, A_Q = embed_a(DOC_TEXT, Q_TEXT)
    U.check(A_DOC.shape == (len(DOCS), 128) and abs(float(np.linalg.norm(A_DOC[0])) - 1) < 1e-4, "2,000 unit vectors of 128 numbers")
except NotImplementedError:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)
    svd = TruncatedSVD(128, random_state=0)
    A_DOC = svd.fit_transform(vec.fit_transform(DOC_TEXT)); A_Q = svd.transform(vec.transform(Q_TEXT))
    A_DOC = (A_DOC / np.linalg.norm(A_DOC, axis=1, keepdims=True)).astype("float32")
    A_Q = (A_Q / np.linalg.norm(A_Q, axis=1, keepdims=True)).astype("float32")
    print("✏️ embed_a() is not written yet: a reference version stands in")

# %% [markdown]
# ## 2 · Model B: the course encoder (6')
#
# The encoder gives one 128-number vector per token. Mean pooling averages the vectors of the real tokens (not the
# padding) into one vector per request.
#
# ✏️ **Exercise** · Write `embed_b(texts)`: tokenise a batch with `TOK(..., padding=True, truncation=True,
# return_tensors="pt")`, run `ENC`, average `last_hidden_state` over the positions where `attention_mask` is 1,
# scale to unit length, and return a float32 array. Work in batches of 128 under `torch.no_grad()`.

# %%
ENC, TOK = U.load_encoder(), U.hf_tokenizer()


def embed_b(texts: list[str]):
    # BEGIN SOLUTION
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 128):
            enc = TOK(texts[i:i + 128], padding=True, truncation=True, return_tensors="pt")
            h = ENC(**{k: enc[k] for k in ("input_ids", "attention_mask")}).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=-1).numpy())
    return np.vstack(out).astype("float32")
    # END SOLUTION


# %%
with U.Timer() as t:
    try:
        B_DOC, B_Q = embed_b(DOC_TEXT), embed_b(Q_TEXT)
        U.check(np.allclose(B_DOC[:5], U.encode(DOC_TEXT[:5], ENC, TOK, normalised=True), atol=1e-4), "same vectors as U.encode")
    except NotImplementedError:
        B_DOC, B_Q = U.encode(DOC_TEXT, ENC, TOK, normalised=True), U.encode(Q_TEXT, ENC, TOK, normalised=True)
        print("✏️ embed_b() is not written yet: U.encode stands in")
print(f"embedded {len(DOCS) + len(QUERIES)} texts in {t.ms / 1000:.1f} s on this machine (machine dependent)")

# %% [markdown]
# ## 3 · A vector index (6')
#
# With unit vectors, the inner product is the cosine similarity. `faiss.IndexFlatIP` compares a query with every
# vector: exact, and fast enough for 2,000 requests.
#
# ✏️ **Exercise** · Write `search(doc_vecs, q_vecs, k)`: build an `IndexFlatIP`, add the documents, search the
# queries, and return for each query the list of the k request ids found, best first.

# %%
def search(doc_vecs, q_vecs, k: int = 10) -> list[list[str]]:
    # BEGIN SOLUTION
    index = faiss.IndexFlatIP(doc_vecs.shape[1])
    index.add(doc_vecs)
    _, idx = index.search(q_vecs, k)
    return [[IDS[i] for i in row] for row in idx]
    # END SOLUTION


# %%
try:
    FOUND = {"A: TF-IDF + SVD": search(A_DOC, A_Q), "B: course encoder": search(B_DOC, B_Q)}
except NotImplementedError:
    def _s(d, q, k=10):
        ix = faiss.IndexFlatIP(d.shape[1]); ix.add(d)
        return [[IDS[i] for i in row] for row in ix.search(q, k)[1]]
    FOUND = {"A: TF-IDF + SVD": _s(A_DOC, A_Q), "B: course encoder": _s(B_DOC, B_Q)}
    print("✏️ search() is not written yet: a reference version stands in")
print(QUERIES[0]["text"])
for name, found in FOUND.items():
    print(f"  {name}: {found[0][:5]}")

# %% [markdown]
# ## 4 · Recall at ten (10')
#
# For one query, recall at k is the share of its relevant requests that appear in the first k results. Every query
# here has between 2 and 8 relevant requests, so a perfect search scores 1.0.
#
# ✏️ **Exercise** · Write `recall_at_k(found, relevant, k)` for one query, then `table(found)`: the mean recall at
# ten over all queries, over the English queries and over the Arabic ones.

# %%
def recall_at_k(found: list[str], relevant: list[str], k: int = 10) -> float:
    # BEGIN SOLUTION
    return len(set(found[:k]) & set(relevant)) / len(relevant)
    # END SOLUTION


def table(found: list[list[str]]) -> dict:
    # BEGIN SOLUTION
    rec = [recall_at_k(f, q["relevant"]) for f, q in zip(found, QUERIES)]
    by = lambda lang: [r for r, q in zip(rec, QUERIES) if q["lang"] == lang]
    mean = lambda xs: sum(xs) / len(xs)
    return {"all": U.r4(mean(rec)), "en": U.r4(mean(by("en"))), "ar": U.r4(mean(by("ar")))}
    # END SOLUTION


# %%
try:
    U.check(recall_at_k(["a", "b", "c"], ["b", "x"], 10) == 0.5, "one of two relevant found is 0.5")
    RECALL = {name: table(found) for name, found in FOUND.items()}
except NotImplementedError:
    RECALL = U.reference("D1_3_recall")
    print("✏️ not written yet: reference recall loaded (variant 0)")
print(f"{'model':<20} {'all':>6} {'en':>6} {'ar':>6}   (recall at 10, 50 queries: 25 en, 25 ar)")
for name, r in RECALL.items():
    print(f"{name:<20} {r['all']:6.2f} {r['en']:6.2f} {r['ar']:6.2f}")

# %% [markdown]
# ## 5 · Read three misses (7')
#
# A number says how often search fails; reading the failures says why. The cell picks three queries (by your
# variant) where model B missed at least one relevant request and prints what it should have found and what it
# found instead.

# %%
rng = random.Random(U.seed(13))
missed = [i for i, q in enumerate(QUERIES) if not set(q["relevant"]) <= set(FOUND["B: course encoder"][i][:10])]
by_id = {r["id"]: r for r in DOCS}
for i in rng.sample(missed, min(3, len(missed))):
    q = QUERIES[i]
    print(f"\n{q['qid']} ({q['variety']}): {q['text']}")
    for rid in q["relevant"]:
        mark = "found" if rid in FOUND["B: course encoder"][i] else "MISSED"
        print(f"   {mark:6} {rid} ({by_id[rid]['variety']}): {by_id[rid]['text'][:90]}")
    print("   top 3 instead:", [by_id[x]["text"][:60] for x in FOUND["B: course encoder"][i][:3]])

# %% [markdown]
# 🔍 For each miss, name the cause in your note: another language than the query, a location written another way, a
# different template for the same problem, or a near neighbour with the same problem at another place.

# %%
U.save_json(U.artifacts("D1_3") / "recall.json", {"variant": U.VARIANT, "recall_at_10": RECALL})

# %% [markdown]
# ## ✱ Stretch · An approximate index
#
# Build `faiss.IndexIVFFlat` with 32 lists over model B's vectors (train it on the documents), search with
# `nprobe = 1` and then `nprobe = 8`, and compare recall at ten with the exact index. What do you trade for speed?

# %% [markdown]
# ## Checkpoint
#
# 1. Why fit TF-IDF and SVD on the documents only, never on the queries?
#    <details><summary>Answer</summary>Queries arrive one at a time in use; fitting on them would use information the service will not have.</details>
# 2. Model B was trained with English and Arabic pairs. Which column should that help?
#    <details><summary>Answer</summary>Queries whose relevant requests are in the other language: the pairs pull a request and its translation together.</details>
# 3. Recall at ten is 0.8 for one model. What does that not tell you?
#    <details><summary>Answer</summary>Where the relevant requests rank inside the ten, and how each language does on its own.</details>
#
# **Carry forward.** `artifacts/D1_3/recall.json`.

# %% [markdown]
# ## Lab note (graded)
#
# Copy `lab_note_template.md` and fill it for Lab 1.3: your variant, the recall table, and the three misses of
# task 5 with a cause for each and one change you would try first.
