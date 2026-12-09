# %% [markdown]
# # Lab 3.3 · Fit training into a memory budget
#
# Day 3 · Session 3 (Quantised low-rank adapters) · 35 min. Added lab (beyond the catalog's lab list). AI tutor:
# an assistant may explain, not write your code.
#
# The frozen weights of an adapter run are only read, so they can be stored in fewer bits. You quantise the
# encoder's weight matrices to four bits by blocks, measure what the rounding costs, train an adapter on the
# quantised base, and choose the configuration that fits a memory budget, here and for a model a thousand times
# larger.
#
# **Reference state.** The course encoder in `data/encoder/` and the train and test splits. Lab 3.2's adapter run
# is not needed: the course's own figures for it are in `data/reference/D3_2_lora.json`.
#
# **Tasks**
# - [ ] 1 · Blockwise 4-bit quantisation by hand (8')
# - [ ] 2 · Rounding error by block size (6')
# - [ ] 3 · A frozen quantised layer with an adapter (7')
# - [ ] 4 · Train and score on the router task (7')
# - [ ] 5 · Which configuration fits the budget (7')
# - [ ] ✱ Stretch · Quantise the embeddings too and measure what the scores lose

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
BASE = BertForSequenceClassification.from_pretrained(str(U.ENCODER_DIR), num_labels=8, dtype=torch.float32)
W = BASE.bert.encoder.layer[0].attention.self.query.weight.detach().clone()
print("one weight matrix:", tuple(W.shape), "| quick:", U.QUICK, "| variant:", U.VARIANT)

# %% [markdown]
# ## 1 · Four bits by blocks (8')
#
# Cut the flattened weights into blocks of `block` numbers. In each block, the scale is the largest absolute value
# divided by 7, and each weight becomes the nearest whole number of scales, between -7 and 7: fifteen levels, which
# fit in four bits. Dequantising multiplies back.
#
# ✏️ **Exercise** · Write `quantise(w, block)` returning `(codes, scales)` (codes as `int8`, one scale per block,
# padding the last block with zeros) and `dequantise(codes, scales, shape)`.

# %%
def quantise(w: torch.Tensor, block: int) -> tuple:
    # BEGIN SOLUTION
    flat = w.flatten()
    pad = (-len(flat)) % block
    blocks = torch.cat([flat, flat.new_zeros(pad)]).view(-1, block)
    scales = blocks.abs().amax(dim=1).clamp(min=1e-12) / 7
    codes = torch.round(blocks / scales[:, None]).clamp(-7, 7).to(torch.int8)
    return codes, scales
    # END SOLUTION


def dequantise(codes: torch.Tensor, scales: torch.Tensor, shape) -> torch.Tensor:
    # BEGIN SOLUTION
    flat = (codes.float() * scales[:, None]).flatten()
    return flat[: math.prod(shape)].view(shape)
    # END SOLUTION


# %%
try:
    codes, scales = quantise(W, 64)
    back = dequantise(codes, scales, W.shape)
    U.check(codes.dtype == torch.int8 and int(codes.abs().max()) <= 7, "codes are whole numbers from -7 to 7")
    U.check(len(scales) == math.ceil(W.numel() / 64), "one scale per block of 64")
    U.check(((back - W).abs().view(-1, 64).amax(1) <= scales / 2 + 1e-7).all().item(), "every error is at most half a step")
except NotImplementedError:
    def quantise(w, block):  # reference version, so the rest of the lab runs
        flat = w.flatten()
        blocks = torch.cat([flat, flat.new_zeros((-len(flat)) % block)]).view(-1, block)
        scales = blocks.abs().amax(dim=1).clamp(min=1e-12) / 7
        return torch.round(blocks / scales[:, None]).clamp(-7, 7).to(torch.int8), scales

    def dequantise(codes, scales, shape):
        return (codes.float() * scales[:, None]).flatten()[: math.prod(shape)].view(shape)
    print("✏️ quantise() or dequantise() is not written yet: a reference version stands in")

# %% [markdown]
# ## 2 · Rounding error by block size (6')
#
# A smaller block follows the local range of the weights more closely, but stores more scales. Each code takes
# half a byte once two are packed in a byte; each scale is kept in float16 (2 bytes).

# %%
print(f"{'block':>7}{'mean |error|':>14}{'largest':>10}{'bytes per weight':>18}")
ERRS = {}
for block in (16, 64, 256, W.numel()):
    c, s = quantise(W, block)
    err = (dequantise(c, s, W.shape) - W).abs()
    ERRS[block] = {"mean": U.r4(err.mean()), "max": U.r4(err.max()), "bytes_per_weight": U.r4(0.5 + 2 * len(s) / W.numel())}
    print(f"{block:>7}{ERRS[block]['mean']:>14.5f}{ERRS[block]['max']:>10.4f}{ERRS[block]['bytes_per_weight']:>18.4f}")
print("float32 takes 4 bytes per weight; float16 takes 2.")

# %% [markdown]
# 🔍 Which block size would you choose, and what would you watch for a weight matrix with one very large value?

# %% [markdown]
# ## 3 · A frozen quantised layer with an adapter (7')
#
# `QLoRALinear` keeps only the codes and scales of the base weight (no float copy), dequantises in `forward`, and
# adds a trainable low-rank correction as in Lab 3.2.
#
# ✏️ **Exercise** · Write `forward(x)`: `x · dequantised Wᵀ + bias + (x·Aᵀ·Bᵀ)·scale`.

# %%
class QLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, block: int = 64, adapter: bool = True):
        super().__init__()
        codes, scales = quantise(base.weight.detach(), block)
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales.half())
        self.register_buffer("bias", base.bias.detach().clone())
        self.shape, self.scale = tuple(base.weight.shape), alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features)) if adapter else None
        self.B = nn.Parameter(torch.zeros(base.out_features, r)) if adapter else None

    def forward(self, x):
        # BEGIN SOLUTION
        w = dequantise(self.codes, self.scales.float(), self.shape)
        out = x @ w.T + self.bias
        if self.A is not None:
            out = out + (x @ self.A.T @ self.B.T) * self.scale
        return out
        # END SOLUTION


def quantise_model(model, block: int = 64, r: int = 8):
    """Every linear layer of the encoder becomes a frozen 4-bit layer; query and value also get an adapter."""
    for p in model.parameters():
        p.requires_grad = False
    for layer in model.bert.encoder.layer:
        s = layer.attention.self
        for name in ("query", "key", "value"):
            setattr(s, name, QLoRALinear(getattr(s, name), r=r, block=block, adapter=name != "key"))
        layer.attention.output.dense = QLoRALinear(layer.attention.output.dense, block=block, adapter=False)
        layer.intermediate.dense = QLoRALinear(layer.intermediate.dense, block=block, adapter=False)
        layer.output.dense = QLoRALinear(layer.output.dense, block=block, adapter=False)
    for p in list(model.bert.pooler.parameters()) + list(model.classifier.parameters()):
        p.requires_grad = True
    return model


# %%
lin = BASE.bert.encoder.layer[0].attention.self.query
x = torch.randn(3, 128, generator=torch.Generator().manual_seed(U.seed(3)))
try:
    q = QLoRALinear(lin)
    with torch.no_grad():
        exact = x @ dequantise(q.codes, q.scales.float(), q.shape).T + q.bias
        U.check(torch.allclose(q(x), exact, atol=1e-5), "forward = dequantised weights + bias + a zero adapter (B starts at zero)")
        rel = ((q(x) - lin(x)).norm() / lin(x).norm()).item()
    U.check(rel < 0.2, "the 4-bit layer's output stays within 20% of the float layer's")
    print(f"relative output error of the 4-bit layer on random input: {rel:.1%}")
except NotImplementedError:
    def _forward(self, x):  # reference version, so the rest of the lab runs
        out = x @ dequantise(self.codes, self.scales.float(), self.shape).T + self.bias
        return out if self.A is None else out + (x @ self.A.T @ self.B.T) * self.scale
    QLoRALinear.forward = _forward
    print("✏️ forward() is not written yet: a reference version stands in")

# %% [markdown]
# ## 4 · Train and score (7')

# %%
def pad(rows):
    width = max(len(x) for x in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    att = torch.zeros(len(rows), width, dtype=torch.long)
    for i, x in enumerate(rows):
        ids[i, :len(x)], att[i, :len(x)] = torch.tensor(x), 1
    return ids, att


def fit_and_score(model, lr: float, epochs: int) -> dict:
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    with U.Timer() as t:
        for ep in range(epochs):
            perm = torch.randperm(len(X_TR)).tolist()
            for i in range(0, len(perm), 32):
                ids, att = pad([X_TR[j] for j in perm[i:i + 32]])
                loss = model(input_ids=ids, attention_mask=att, labels=Y_TR[perm[i:i + 32]]).loss
                opt.zero_grad()
                loss.backward()
                opt.step()
    model.eval()
    pred = []
    with torch.no_grad():
        for i in range(0, len(X_TE), 128):
            ids, att = pad(X_TE[i:i + 128])
            pred += model(input_ids=ids, attention_mask=att).logits.argmax(-1).tolist()
    f1 = f1_score([r["label"] for r in TEST], [U.DEPTS[k] for k in pred], labels=U.DEPTS, average="macro")
    return {"macro_f1": U.r4(f1), "trainable": sum(p.numel() for p in params), "seconds": round(t.ms / 1000, 1)}


U.set_seed(21)
QMODEL = quantise_model(BertForSequenceClassification.from_pretrained(str(U.ENCODER_DIR), num_labels=8,
                                                                      dtype=torch.float32))
RUN = fit_and_score(QMODEL, lr=2e-3, epochs=U.pick(6, 2))
REF = U.reference("D3_2_lora")["runs"]
print("4-bit base with adapters:", RUN)
print("course run of Lab 3.2, float32 base with adapters:", {k: REF["adapter r=8"][k] for k in ("macro_f1", "trainable")})
print("course run of Lab 3.2, full fine-tuning:", {k: REF["full fine-tuning"][k] for k in ("macro_f1", "trainable")})
print("Training times are on this machine (machine dependent); dequantising in every step adds work in every step: the saving is memory, not time.")

# %% [markdown]
# ## 5 · The memory budget (7')
#
# Training memory, leaving out the activations: the base weights at their storage size, plus 4 bytes of weight,
# 4 of gradient and 8 of AdamW state for every trainable parameter.
#
# ✏️ **Exercise** · Write `training_gb(n_params, trainable, base_bytes_per_weight)` and use it for the three
# configurations of a model of seven billion parameters with 0.1% trainable parameters in the adapter runs:
# full fine-tuning in float32, an adapter on a float16 base, an adapter on a 4-bit base with blocks of 64.

# %%
def training_gb(n_params: float, trainable: float, base_bytes_per_weight: float) -> float:
    # BEGIN SOLUTION
    if trainable == n_params:  # full fine-tuning: every weight is trained, none is only stored
        return n_params * 16 / 1e9
    return (n_params * base_bytes_per_weight + trainable * 16) / 1e9
    # END SOLUTION


# %%
N = 7e9
try:
    PLAN = {"full fine-tuning, float32": training_gb(N, N, 4),
            "adapter, float16 base": training_gb(N, N * 0.001, 2),
            "adapter, 4-bit base (block 64)": training_gb(N, N * 0.001, ERRS[64]["bytes_per_weight"])}
    U.check(abs(PLAN["full fine-tuning, float32"] - 112) < 1e-6, "full fine-tuning: 16 bytes for each of 7 billion")
    BUDGET = 16
    for k, v in PLAN.items():
        print(f"{k:<32}{v:>8.1f} GB   {'fits' if v <= BUDGET else 'does not fit'} in {BUDGET} GB before activations")
    U.save_json(U.artifacts("D3_3") / "budget.json", {"errors": {str(k): v for k, v in ERRS.items()}, "run": RUN,
                                                      "plan_gb": {k: U.r4(v) for k, v in PLAN.items()}})
except NotImplementedError:
    print("✏️ training_gb() is not written yet")

# %% [markdown]
# 🔍 Activations, the batch and the sequence length come on top of these figures. Which of the three leaves room
# for them in the budget?

# %% [markdown]
# ## ✱ Stretch · Quantise the embeddings too
#
# The word embeddings are about two thirds of this encoder's weights. Quantise them with the same function, put
# the dequantised values back, and score the trained model again. What does the score lose, and what does the
# memory gain?

# %% [markdown]
# ## Checkpoint
#
# 1. Why does each block keep its own scale?
#    <details><summary>Answer</summary>One large weight would otherwise widen the step for the whole matrix and round small weights to zero.</details>
# 2. Why can the frozen base be quantised but not the adapter?
#    <details><summary>Answer</summary>The adapter is updated by small steps that four-bit levels could not hold; the base is only read.</details>
# 3. A four-bit base saves memory. Does it also make training faster?
#    <details><summary>Answer</summary>No: every forward pass dequantises the weights first, which adds work. The saving is memory, not time; on this small model the two runs take about as long.</details>
#
# **Carry forward.** `artifacts/D3_3/budget.json`.
