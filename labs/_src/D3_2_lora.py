# %% [markdown]
# # Lab 3.2 · Adapt a model with low-rank adapters
#
# Day 3 · Session 2 (Low-rank adapters) · 35 min. AI tutor: an assistant may explain, not write your code.
#
# Full fine-tuning updates every weight and keeps an optimiser state for each. A low-rank adapter freezes the
# weight matrix `W` and learns a correction `B·A` of rank `r`, so only `r·(d_in + d_out)` numbers train per wrapped
# layer. You write the adapter, wrap the encoder's query and value projections, train the router with it and with
# full fine-tuning on the same split, and count what each run trains, stores and scores.
#
# **Reference state.** `data/requests.jsonl` (train and test splits) and the course encoder in `data/encoder/`.
# Nothing from Lab 3.1.
#
# **Tasks**
# - [ ] 1 · A low-rank adapter layer and its test (8')
# - [ ] 2 · Wrap the query and value projections; freeze the rest (6')
# - [ ] 3 · Train with the adapter (7')
# - [ ] 4 · Full fine-tuning on the same split (6')
# - [ ] 5 · Memory and scores in one table (8')
# - [ ] ✱ Stretch · Try ranks 2, 8 and 32 and plot F1 against trainable parameters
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

import io
import math
import torch
from torch import nn
from sklearn.metrics import f1_score
from transformers import BertForSequenceClassification
from transformers.utils import logging as hf_logging
import nlp_utils as U

hf_logging.set_verbosity_error()
TRAIN, TEST = U.load_requests("train"), U.load_requests("test")
TOK = U.hf_tokenizer()
X_TR = TOK([U.normalise(r["text"]) for r in TRAIN], truncation=True)["input_ids"]
X_TE = TOK([U.normalise(r["text"]) for r in TEST], truncation=True)["input_ids"]
Y_TR = torch.tensor([U.DEPTS.index(r["label"]) for r in TRAIN])
print(len(TRAIN), "train,", len(TEST), "test | quick:", U.QUICK, "| variant:", U.VARIANT)


def pad(rows):
    width = max(len(x) for x in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    att = torch.zeros(len(rows), width, dtype=torch.long)
    for i, x in enumerate(rows):
        ids[i, :len(x)], att[i, :len(x)] = torch.tensor(x), 1
    return ids, att


def fresh_model():
    """The course encoder with a new routing head (pooler and classifier start from random weights)."""
    U.set_seed(21)
    return BertForSequenceClassification.from_pretrained(str(U.ENCODER_DIR), num_labels=8, dtype=torch.float32)


def fit(model, lr: float, epochs: int) -> dict:
    """Train what requires a gradient; return the run's time and the bytes held by gradients and AdamW."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    with U.Timer() as t:
        for ep in range(epochs):
            perm, total = torch.randperm(len(X_TR)).tolist(), 0.0
            for i in range(0, len(perm), 32):
                b = perm[i:i + 32]
                ids, att = pad([X_TR[j] for j in b])
                out = model(input_ids=ids, attention_mask=att, labels=Y_TR[b])
                opt.zero_grad()
                out.loss.backward()
                opt.step()
                total += out.loss.item() * len(b)
            print(f"epoch {ep + 1}: mean loss {total / len(perm):.3f}")
    model.eval()
    grads = sum(p.grad.numel() * p.grad.element_size() for p in params if p.grad is not None)
    states = sum(v.numel() * v.element_size() for s in opt.state.values() for v in s.values() if torch.is_tensor(v) and v.dim())
    return {"seconds": round(t.ms / 1000, 1), "grad_bytes": grads, "optimiser_bytes": states}


def macro_f1(model) -> float:
    pred = []
    with torch.no_grad():
        for i in range(0, len(X_TE), 128):
            ids, att = pad(X_TE[i:i + 128])
            pred += model(input_ids=ids, attention_mask=att).logits.argmax(-1).tolist()
    return U.r4(f1_score([r["label"] for r in TEST], [U.DEPTS[k] for k in pred], labels=U.DEPTS, average="macro"))


# %% [markdown]
# ## 1 · The adapter layer (8')
#
# `LoRALinear` holds the frozen `base` layer and two new matrices: `A` of shape `(r, d_in)` with small random
# values and `B` of shape `(d_out, r)` of zeros, so the wrapped layer starts out exactly equal to the base. Its
# output is `base(x) + (x·Aᵀ·Bᵀ)·(alpha / r)`.
#
# ✏️ **Exercise** · Write `forward(x)`.

# %%
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        # BEGIN SOLUTION
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale
        # END SOLUTION


# %%
torch.manual_seed(0)
lin = nn.Linear(16, 12)
x = torch.randn(5, 16)
try:
    lo = LoRALinear(lin, r=4, alpha=8)
    U.check(torch.allclose(lo(x), lin(x)), "at the start the adapter changes nothing (B is zero)")
    with torch.no_grad():
        lo.B.normal_()
    merged = lin.weight + lo.scale * lo.B @ lo.A
    U.check(torch.allclose(lo(x), x @ merged.T + lin.bias, atol=1e-5), "output equals a layer with W + (alpha/r)·B·A")
except NotImplementedError:
    def _forward(self, x):  # reference version, so the rest of the lab runs
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale
    LoRALinear.forward = _forward
    print("✏️ forward() is not written yet: a reference version stands in")

# %% [markdown]
# ## 2 · Wrap and freeze (6')
#
# ✏️ **Exercise** · Write `add_adapters(model, r)`: freeze every parameter, replace `attention.self.query` and
# `attention.self.value` of every layer of `model.bert.encoder.layer` with a `LoRALinear` around the original, and
# unfreeze the new head (`model.bert.pooler` and `model.classifier`, which start from random weights). Return the
# model.

# %%
def add_adapters(model, r: int = 8):
    # BEGIN SOLUTION
    for p in model.parameters():
        p.requires_grad = False
    for layer in model.bert.encoder.layer:
        att = layer.attention.self
        att.query = LoRALinear(att.query, r=r)
        att.value = LoRALinear(att.value, r=r)
    for p in list(model.bert.pooler.parameters()) + list(model.classifier.parameters()):
        p.requires_grad = True
    return model
    # END SOLUTION


def count(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    return total, sum(p.numel() for p in model.parameters() if p.requires_grad)


# %%
RANK = 8
try:
    LORA = add_adapters(fresh_model(), RANK)
except NotImplementedError:
    def add_adapters(model, r=8):  # reference version, so the rest of the lab runs
        for p in model.parameters():
            p.requires_grad = False
        for layer in model.bert.encoder.layer:
            s = layer.attention.self
            s.query, s.value = LoRALinear(s.query, r=r), LoRALinear(s.value, r=r)
        for p in list(model.bert.pooler.parameters()) + list(model.classifier.parameters()):
            p.requires_grad = True
        return model
    LORA = add_adapters(fresh_model(), RANK)
    print("✏️ add_adapters() is not written yet: a reference version stands in")
total, trainable = count(LORA)
adapter_only = sum(p.numel() for n, p in LORA.named_parameters() if n.endswith((".A", ".B")))
U.check(adapter_only == 2 * 2 * RANK * (128 + 128), "adapter size: layers × projections × r·(d_in + d_out)")
print(f"{trainable:,} of {total:,} parameters train ({100 * trainable / total:.1f}%); {adapter_only:,} of them in adapters")

# %% [markdown]
# ## 3 · Train with the adapter (7')
#
# An adapter usually takes a larger learning rate than full fine-tuning: it starts at zero and has few numbers to
# move.

# %%
RUN = {"adapter r=8": fit(LORA, lr=2e-3, epochs=U.pick(6, 2))}
RUN["adapter r=8"].update(trainable=trainable, macro_f1=macro_f1(LORA))
print(RUN["adapter r=8"])

# %% [markdown]
# ## 4 · Full fine-tuning on the same split (6')

# %%
FULL = fresh_model()
RUN["full fine-tuning"] = fit(FULL, lr=3e-4, epochs=U.pick(4, 2))
RUN["full fine-tuning"].update(trainable=count(FULL)[1], macro_f1=macro_f1(FULL))
print(RUN["full fine-tuning"])

# %% [markdown]
# ## 5 · Memory and scores (8')
#
# Training memory beyond the weights is a gradient (4 bytes) and two AdamW moments (8 bytes) per trainable
# parameter. What you ship differs too: the full run ships a whole model; the adapter run ships the adapters and
# the head, and reuses the frozen encoder everyone already has.
#
# ✏️ **Exercise** · Write `expected_bytes(trainable)`: the gradient and optimiser bytes the rule above predicts.
# Then `saved_bytes(model, only_trainable)`: the size of `torch.save` of the state dict (all of it, or only the
# parameters that train) written to an in-memory buffer.

# %%
def expected_bytes(trainable: int) -> int:
    # BEGIN SOLUTION
    return trainable * (4 + 8)
    # END SOLUTION


def saved_bytes(model, only_trainable: bool) -> int:
    # BEGIN SOLUTION
    keep = {n for n, p in model.named_parameters() if p.requires_grad or not only_trainable}
    state = {k: v for k, v in model.state_dict().items() if k in keep or not only_trainable}
    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.getbuffer().nbytes
    # END SOLUTION


# %%
try:
    for name, model in (("adapter r=8", LORA), ("full fine-tuning", FULL)):
        run = RUN[name]
        U.check(run["grad_bytes"] + run["optimiser_bytes"] == expected_bytes(run["trainable"]),
                f"{name}: measured gradient and AdamW bytes equal 12 per trainable parameter")
        run["shipped_bytes"] = saved_bytes(model, only_trainable=(name != "full fine-tuning"))
except NotImplementedError:
    print("✏️ expected_bytes() or saved_bytes() is not written yet")
print(f"{'run':<18}{'trainable':>11}{'grad+AdamW':>12}{'shipped':>10}{'macro F1':>10}{'time':>8}")
for name, run in RUN.items():
    print(f"{name:<18}{run['trainable']:>11,}{(run['grad_bytes'] + run['optimiser_bytes']) / 1e6:>10.2f}MB"
          f"{run.get('shipped_bytes', 0) / 1e6:>8.2f}MB{run['macro_f1']:>10.3f}{run['seconds']:>7.0f}s")
print("Times are on this machine (machine dependent); the byte counts are not.")
U.save_json(U.artifacts("D3_2") / "lora.json", {"variant": U.VARIANT, "rank": RANK, "runs": RUN})

# %% [markdown]
# 🔍 The weights themselves (about 3.2 MB in float32) are held in both runs. On this small encoder the saving looks
# modest; redo the arithmetic for a model of one billion parameters with the same share of trainable parameters.

# %% [markdown]
# ## ✱ Stretch · Rank against score
#
# Train adapters of rank 2, 8 and 32 (same epochs and learning rate), and plot macro F1 against trainable
# parameters. Where does a larger rank stop paying?

# %% [markdown]
# ## Checkpoint
#
# 1. Why is `B` initialised to zeros and not `A` as well?
#    <details><summary>Answer</summary>With B at zero the wrapped layer starts equal to the base; if both were zero no gradient would reach either.</details>
# 2. A query projection is 128 by 128. How many numbers does a rank-8 adapter on it train?
#    <details><summary>Answer</summary>8 × (128 + 128) = 2,048, against 16,384 in the matrix itself.</details>
# 3. Can the adapter be folded into the base weight for serving, and what does that cost at run time?
#    <details><summary>Answer</summary>Yes, W + (alpha/r)·B·A; the merged layer runs exactly as fast as the original.</details>
#
# **Carry forward.** `artifacts/D3_2/lora.json`. Lab 3.3 starts from the encoder again.

# %% [markdown]
# ## Lab note (graded)
#
# Copy `lab_note_template.md` and fill it for Lab 3.2: your variant, the table of task 5, and in three sentences
# which run you would choose for a department that wants weekly retraining, and why.
