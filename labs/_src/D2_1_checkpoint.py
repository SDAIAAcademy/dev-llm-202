# %% [markdown]
# # Lab 2.1 · Read a checkpoint and its model card
#
# Day 2 · Session 1 (Encoders, decoders and pretrained checkpoints) · 35 min. Added lab (beyond the catalog's lab
# list). AI tutor: an assistant may explain, not write your code.
#
# Before you build on a checkpoint, read it: what it holds, what it costs in memory, what it was trained to do and
# what its card says it cannot do. You open the course encoder as you would open any downloaded checkpoint.
#
# **Reference state.** `data/encoder/` (`config.json`, `model.safetensors`, `tokenizer.json`, `MODEL_CARD.md`),
# `data/requests.jsonl`. Nothing from Day 1.
#
# **Tasks**
# - [ ] 1 · Config and parameters by layer, by hand and in code (8')
# - [ ] 2 · Memory in float32, float16, int8 and 4-bit (6')
# - [ ] 3 · Fill a masked token in both languages (6')
# - [ ] 4 · Full against causal attention mask (8')
# - [ ] 5 · Three limits from the card, checked on data (7')
# - [ ] ✱ Stretch · Find which of the card's limits your later labs will hit first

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

import json
import math
import torch
import nlp_utils as U

CFG = json.loads((U.ENCODER_DIR / "config.json").read_text(encoding="utf-8"))
print({k: CFG[k] for k in ("model_type", "vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
                           "intermediate_size", "max_position_embeddings")})
print((U.ENCODER_DIR / "MODEL_CARD.md").read_text(encoding="utf-8")[:900])

# %% [markdown]
# ## 1 · Parameters by layer (8')
#
# With V the vocabulary, H the hidden size, P the positions and I the feed-forward size:
# - embeddings: V·H + P·H + 1·H (one segment row) + 2H (layer norm)
# - each layer: attention 4·(H·H + H) (query, key, value, output) + 2H (layer norm); feed-forward
#   H·I + I + I·H + H + 2H (layer norm)
#
# ✏️ **Exercise** · Write `count_by_hand(cfg)`: a dict with `embeddings`, `per_layer` and `total` (embeddings plus
# all layers) from the config numbers.

# %%
def count_by_hand(cfg: dict) -> dict:
    # BEGIN SOLUTION
    V, H, P, I, L = cfg["vocab_size"], cfg["hidden_size"], cfg["max_position_embeddings"], cfg["intermediate_size"], cfg["num_hidden_layers"]
    emb = V * H + P * H + cfg["type_vocab_size"] * H + 2 * H
    layer = 4 * (H * H + H) + 2 * H + (H * I + I + I * H + H) + 2 * H
    return {"embeddings": emb, "per_layer": layer, "total": emb + L * layer}
    # END SOLUTION


# %%
ENC = U.load_encoder()
in_code = sum(p.numel() for p in ENC.parameters())
try:
    BY_HAND = count_by_hand(CFG)
    U.check(BY_HAND["total"] == in_code, f"by hand {BY_HAND['total']:,} equals the model's {in_code:,}")
except NotImplementedError:
    BY_HAND = U.reference("D2_1_params")
emb_share = BY_HAND["embeddings"] / BY_HAND["total"]
print(BY_HAND, f"| embeddings are {100 * emb_share:.0f}% of the model")

# %% [markdown]
# 🔍 In a large model the layers dominate. Here the embedding table does. What does that tell you about where a
# small multilingual model spends its parameters?

# %% [markdown]
# ## 2 · Memory by number format (6')
#
# ✏️ **Exercise** · Write `megabytes(n_params, bits)`: the size of the weights in megabytes (10⁶ bytes). Then
# `training_megabytes(n_params)`: full fine-tuning in float32 with Adam keeps weights, gradients and two optimiser
# states, four numbers of 4 bytes per parameter (activations not counted).

# %%
def megabytes(n_params: int, bits: int) -> float:
    # BEGIN SOLUTION
    return n_params * bits / 8 / 1e6
    # END SOLUTION


def training_megabytes(n_params: int) -> float:
    # BEGIN SOLUTION
    return n_params * 4 * 4 / 1e6
    # END SOLUTION


# %%
try:
    MEM = {f"{b}-bit": round(megabytes(in_code, b), 2) for b in (32, 16, 8, 4)}
    MEM["training (float32 + Adam)"] = round(training_megabytes(in_code), 2)
except NotImplementedError:
    MEM = U.reference("D2_1_memory")
for k, v in MEM.items():
    print(f"{k:>26}: {v:8.2f} MB")
on_disk = (U.ENCODER_DIR / "model.safetensors").stat().st_size / 1e6
print(f"{'file on disk (float16)':>26}: {on_disk:8.2f} MB (the masked-token head adds a little)")
try:
    print("A 7-billion-parameter model, for scale:", {f"{b}-bit": f"{megabytes(7_000_000_000, b) / 1000:.1f} GB" for b in (16, 4)})
except NotImplementedError:
    pass

# %% [markdown]
# ## 3 · What an encoder was trained to do (6')
#
# The encoder learnt by filling in hidden tokens, looking both left and right. Its masked-token head still does.
#
# ✏️ **Exercise** · Write `fill(text, k)`: normalise and tokenise the text (it holds one `[MASK]`), run the masked
# model, and return the k most likely tokens for the masked position.

# %%
MLM, TOK = U.load_encoder("mlm"), U.hf_tokenizer()


def fill(text: str, k: int = 5) -> list[str]:
    # BEGIN SOLUTION
    enc = TOK(U.normalise(text).replace("[mask]", "[MASK]"), return_tensors="pt")
    pos = (enc["input_ids"][0] == TOK.mask_token_id).nonzero()[0, 0]
    with torch.no_grad():
        logits = MLM(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits[0, pos]
    return TOK.convert_ids_to_tokens(torch.topk(logits, k).indices.tolist())
    # END SOLUTION


# %%
for text in ["The waste [MASK] WC-2210 is overflowing on Street 318.", "حاوية [MASK] ممتلئة في الحي 6.",
             "Traffic [MASK] TS-0118 is stuck on red."]:
    try:
        print(text, "->", fill(text))
    except NotImplementedError:
        print("✏️ fill() is not written yet")
        break

# %% [markdown]
# ## 4 · Full against causal attention (8')
#
# An encoder lets every token attend to every other token. A decoder, which generates left to right, uses a
# **causal mask**: token i sees tokens 0..i only. You apply both masks to the same head of layer 0.
#
# ✏️ **Exercise** · Write `weights(x, h, causal)`: as in Lab 1.4, the attention weights of head `h`, but when
# `causal` is true set the scores above the diagonal to minus infinity before the softmax.

# %%
def weights(x: torch.Tensor, h: int, causal: bool) -> torch.Tensor:
    # BEGIN SOLUTION
    att = ENC.encoder.layer[0].attention.self
    d = ENC.config.hidden_size // ENC.config.num_attention_heads
    q, k = att.query(x)[:, h * d:(h + 1) * d], att.key(x)[:, h * d:(h + 1) * d]
    s = q @ k.T / math.sqrt(d)
    if causal:
        s = s.masked_fill(torch.triu(torch.ones_like(s, dtype=torch.bool), diagonal=1), float("-inf"))
    return torch.softmax(s, dim=-1).detach()
    # END SOLUTION


# %%
def first_vectors(text):
    ids = TOK(U.normalise(text), return_tensors="pt")["input_ids"]
    with torch.no_grad():
        return ENC.embeddings(input_ids=ids)[0]


a = first_vectors("The drain is blocked in District 3.")
b = first_vectors("The drain is blocked in District 9.")
try:
    for causal in (False, True):
        wa, wb = weights(a, 0, causal), weights(b, 0, causal)
        same = torch.allclose(wa[1], wb[1], atol=1e-6)
        print(f"causal={causal}: row of token 1 {'unchanged' if same else 'changed'} when the last digit changes")
    U.check(torch.allclose(weights(a, 0, True)[1], weights(b, 0, True)[1], atol=1e-6), "a causal row ignores later tokens")
except NotImplementedError:
    print("✏️ weights() is not written yet")

# %% [markdown]
# 🔍 For routing a finished request, does any token need to be blind to the words after it?

# %% [markdown]
# ## 5 · The card's limits, checked (7')
#
# The card names limits. A limit matters when your data hits it.
#
# ✏️ **Exercise** · Write `limits(rows)`: a dict with `gulf_share` (share of requests in Gulf dialect),
# `indic_digit_share` (share of Arabic requests holding an Arabic-Indic digit) and `longest_tokens` (most tokens of
# any normalised request, with `[CLS]` and `[SEP]`), to compare with the 64 positions of the model.

# %%
def limits(rows: list[dict]) -> dict:
    # BEGIN SOLUTION
    ar = [r for r in rows if r["lang"] == "ar"]
    return {"gulf_share": U.r4(sum(r["variety"] == "gulf" for r in rows) / len(rows)),
            "indic_digit_share": U.r4(sum(any("٠" <= c <= "٩" for c in r["text"]) for r in ar) / len(ar)),
            "longest_tokens": max(len(TOK(U.normalise(r["text"]))["input_ids"]) for r in rows)}
    # END SOLUTION


# %%
try:
    LIM = limits(U.load_requests())
except NotImplementedError:
    LIM = U.reference("D2_1_limits")
print(LIM, "| positions:", CFG["max_position_embeddings"])
U.save_json(U.artifacts("D2_1") / "checkpoint.json", {"params": BY_HAND, "memory_mb": MEM, "limits": LIM})

# %% [markdown]
# ## ✱ Stretch · Which limit first?
#
# Of the card's limits, which will Lab 2.4 (routing by language) and Lab 3.1 (entities) hit first? Write one line
# for each, with the number from task 5 that tells you.

# %% [markdown]
# ## Checkpoint
#
# 1. A checkpoint of 0.6 million parameters is stored in float16. About how large is the file?
#    <details><summary>Answer</summary>About 1.2 MB: two bytes per parameter.</details>
# 2. Why is an encoder a natural fit for routing a request?
#    <details><summary>Answer</summary>It reads the whole request in both directions and gives one vector to classify; nothing is generated.</details>
# 3. The card says no Gulf dialect was in training. What do you do with that before choosing the model?
#    <details><summary>Answer</summary>Measure by variety on your own data and report the Gulf results apart.</details>
#
# **Carry forward.** `artifacts/D2_1/checkpoint.json`.
