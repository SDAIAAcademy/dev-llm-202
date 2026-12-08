# %% [markdown]
# # Lab 1.4 · Trace a sentence through the small encoder
#
# Day 1 · Session 4 (Attention and positions) · 35 min. Added lab (beyond the catalog's lab list). AI tutor: an
# assistant may explain, not write your code.
#
# You follow one Arabic and one English request through the course encoder by hand: tokens and ids, embeddings
# plus positions, one attention head computed with matrix products and checked against the model, the pooled
# vector, and a linear head that turns it into a department. This is the trace the supervised check asks for on
# paper.
#
# **Reference state.** The course encoder in `data/encoder/`, `data/requests.jsonl`. Nothing from earlier labs.
#
# **Tasks**
# - [ ] 1 · Tokens, ids and embedding rows for two requests (6')
# - [ ] 2 · Add positions and check the model's first step (6')
# - [ ] 3 · One attention head by hand, checked against the model (10')
# - [ ] 4 · Which tokens each token attends to (6')
# - [ ] 5 · From the pooled vector to a department (7')
# - [ ] ✱ Stretch · Shuffle the word order and see which numbers change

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

import math
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
import nlp_utils as U

ENC, TOK = U.load_encoder(), U.hf_tokenizer()
torch.set_printoptions(precision=3, sci_mode=False)
SENTENCES = {"en": "Street light LP-0412 is not working on Street 215 in District 4.",
             "ar": "عمود الإنارة LP-0412 لا يعمل في شارع 215 في الحي 4."}
cfg = ENC.config
print(f"layers {cfg.num_hidden_layers}, heads {cfg.num_attention_heads}, hidden {cfg.hidden_size}, vocabulary {cfg.vocab_size}")

# %% [markdown]
# ## 1 · Tokens, ids and embedding rows (6')
#
# ✏️ **Exercise** · Write `ids_of(text)`: normalise the text, tokenise it with `TOK` (with `[CLS]` and `[SEP]`) and
# return the list of ids. Then `rows(ids)` returns the token embedding rows: a tensor of shape (tokens, 128) taken
# from `ENC.embeddings.word_embeddings.weight`.

# %%
def ids_of(text: str) -> list[int]:
    # BEGIN SOLUTION
    return TOK(U.normalise(text))["input_ids"]
    # END SOLUTION


def rows(ids: list[int]) -> torch.Tensor:
    # BEGIN SOLUTION
    return ENC.embeddings.word_embeddings.weight[torch.tensor(ids)].detach()
    # END SOLUTION


# %%
try:
    IDS = {k: ids_of(s) for k, s in SENTENCES.items()}
    ROWS = {k: rows(v) for k, v in IDS.items()}
except NotImplementedError:
    IDS = {k: TOK(U.normalise(s))["input_ids"] for k, s in SENTENCES.items()}
    ROWS = {k: ENC.embeddings.word_embeddings.weight[torch.tensor(v)].detach() for k, v in IDS.items()}
    print("✏️ not written yet: reference versions stand in")
for k in IDS:
    print(k, len(IDS[k]), "tokens:", TOK.convert_ids_to_tokens(IDS[k]))
    print("   ids:", IDS[k])
U.check(ROWS["en"].shape == (len(IDS["en"]), cfg.hidden_size), "one row of 128 numbers per token")

# %% [markdown]
# ## 2 · Positions (6')
#
# A token's row is the same wherever the token stands. The encoder adds a **position embedding** (row 0 for the
# first token, row 1 for the second, ...) and a segment row, then applies layer normalisation.
#
# ✏️ **Exercise** · Write `first_step(ids)`: word rows + position rows `0..n-1` + segment row 0, then
# `ENC.embeddings.LayerNorm`. Compare with the model's own `ENC.embeddings(input_ids=...)`.

# %%
def first_step(ids: list[int]) -> torch.Tensor:
    # BEGIN SOLUTION
    e = ENC.embeddings
    n = len(ids)
    x = e.word_embeddings.weight[torch.tensor(ids)] + e.position_embeddings.weight[:n] + e.token_type_embeddings.weight[0]
    return e.LayerNorm(x).detach()
    # END SOLUTION


# %%
with torch.no_grad():
    MODEL_X = {k: ENC.embeddings(input_ids=torch.tensor([v]))[0] for k, v in IDS.items()}
try:
    X = {k: first_step(v) for k, v in IDS.items()}
    U.check(all(torch.allclose(X[k], MODEL_X[k], atol=1e-5) for k in X), "your first step equals the model's")
except NotImplementedError:
    X = MODEL_X
    print("✏️ first_step() is not written yet: the model's own output stands in")

# %% [markdown]
# ## 3 · One attention head by hand (10')
#
# Layer 0 projects every token's vector into a query, a key and a value (128 numbers each), split into 4 heads of
# 32. For head h: scores = Q_h K_hᵀ / √32, a softmax over each row, then the weighted sum of V_h.
#
# ✏️ **Exercise** · Write `head_weights(x, h)`: the (tokens × tokens) attention weights of head `h` in layer 0, from
# `ENC.encoder.layer[0].attention.self.query` and `.key` (each a `Linear`).

# %%
def head_weights(x: torch.Tensor, h: int) -> torch.Tensor:
    # BEGIN SOLUTION
    att = ENC.encoder.layer[0].attention.self
    d = cfg.hidden_size // cfg.num_attention_heads
    q = att.query(x)[:, h * d:(h + 1) * d]
    k = att.key(x)[:, h * d:(h + 1) * d]
    return torch.softmax(q @ k.T / math.sqrt(d), dim=-1).detach()
    # END SOLUTION


# %%
with torch.no_grad():
    out = ENC(input_ids=torch.tensor([IDS["ar"]]), output_attentions=True)
MODEL_ATT = out.attentions[0][0]  # layer 0: (heads, tokens, tokens)
H = U.VARIANT % cfg.num_attention_heads
try:
    W = head_weights(X["ar"], H)
    U.check(torch.allclose(W, MODEL_ATT[H], atol=1e-4), f"head {H} by hand equals the model's attention")
    U.check(torch.allclose(W.sum(-1), torch.ones(len(W)), atol=1e-5), "every row sums to 1")
except NotImplementedError:
    W = MODEL_ATT[H]
    print("✏️ head_weights() is not written yet: the model's own weights stand in")

# %% [markdown]
# ## 4 · Where each token looks (6')
#
# ✏️ **Exercise** · Write `top_attended(w, tokens, k)`: for every token, the k tokens it gives most weight to, with
# the weights rounded to two places.

# %%
def top_attended(w: torch.Tensor, tokens: list[str], k: int = 3) -> dict:
    # BEGIN SOLUTION
    out = {}
    for i, t in enumerate(tokens):
        vals, idx = torch.topk(w[i], k)
        out[f"{i}:{t}"] = [(tokens[j], round(float(v), 2)) for v, j in zip(vals, idx)]
    return out
    # END SOLUTION


# %%
toks = TOK.convert_ids_to_tokens(IDS["ar"])
try:
    TOP = top_attended(W, toks)
except NotImplementedError:
    TOP = {f"{i}:{t}": [] for i, t in enumerate(toks)}
for key, val in TOP.items():
    print(f"{key:>14} -> {val}")

# %% [markdown]
# 🔍 Does any head look mostly at `[CLS]` or `[SEP]`? Do the digits of the street number look at each other? A small
# model's heads are less tidy than diagrams suggest: write what you see, not what you expected.

# %% [markdown]
# ## 5 · From vectors to a department (7')
#
# After two layers, mean pooling gives one vector per request. A linear head (here a logistic regression trained in
# a few seconds on 1,405 training requests) turns it into eight scores, one per department.
#
# ✏️ **Exercise** · Write `scores(vec)`: the eight raw scores `HEAD.coef_ @ vec + HEAD.intercept_`, and `route(vec)`:
# the department with the highest score.

# %%
train = U.load_requests("train")
HEAD = LogisticRegression(max_iter=2000).fit(U.encode([r["text"] for r in train], ENC, TOK), [r["label"] for r in train])
VEC = {k: U.encode([s], ENC, TOK)[0] for k, s in SENTENCES.items()}


def scores(vec) -> np.ndarray:
    # BEGIN SOLUTION
    return HEAD.coef_ @ vec + HEAD.intercept_
    # END SOLUTION


def route(vec) -> str:
    # BEGIN SOLUTION
    return str(HEAD.classes_[int(np.argmax(scores(vec)))])
    # END SOLUTION


# %%
try:
    for k, v in VEC.items():
        s = scores(v)
        print(k, route(v), {str(c): round(float(x), 2) for c, x in zip(HEAD.classes_, s)})
        U.check(route(v) == HEAD.predict([v])[0], "your route equals the head's prediction")
except NotImplementedError:
    for k, v in VEC.items():
        print(k, HEAD.predict([v])[0])
cos = float(VEC["en"] @ VEC["ar"])
print(f"cosine between the English and Arabic request: {cos:.2f}")

# %% [markdown]
# 🔍 The two requests say the same thing in two languages. Is their cosine high? The encoder was trained to pull
# such pairs together (its card says how).

# %%
U.save_json(U.artifacts("D1_4") / "trace.json", {"head": H, "tokens_ar": toks, "ids_ar": IDS["ar"],
                                                  "cosine_en_ar": U.r4(cos)})

# %% [markdown]
# ## ✱ Stretch · Word order
#
# Reverse the words of the English request, run task 3 again and compare the attention and the pooled vector. Then
# zero the position embeddings (on a copy of the model) and repeat. Which numbers change in each case?

# %% [markdown]
# ## Checkpoint
#
# 1. Without position embeddings, what would the encoder see in "Street 215 in District 4" and "Street 4 in District 215"?
#    <details><summary>Answer</summary>The same bag of token vectors: attention alone does not know the order.</details>
# 2. Why divide the scores by √32?
#    <details><summary>Answer</summary>To keep the dot products from growing with the head size, which would make the softmax almost one-hot.</details>
# 3. Which single number of this trace decides the department?
#    <details><summary>Answer</summary>None alone: the largest of the eight scores of the linear head, computed from the whole pooled vector.</details>
#
# **Carry forward.** `artifacts/D1_4/trace.json`.
