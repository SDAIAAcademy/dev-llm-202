# %% [markdown]
# # Lab 3.1 · Train an entity extractor and inspect errors
#
# Day 3 · Session 1 (Token classification for entities) · 35 min. AI tutor: an assistant may explain, not write
# your code.
#
# Routing tells the municipality which department; the crew also needs where and what: the district, the street,
# a landmark, the asset code on the pole or the cover, and when it started. You mask the identifiers, turn the
# labelled character spans into one label per subword, fine-tune a token-classification head on the course
# encoder, and score it on whole entities, by type and by language, with a list of its errors.
#
# **Reference state.** `data/requests.jsonl` with entity spans `[start, end, type]` on the raw text (types `DIST`,
# `STREET`, `LANDMARK`, `ASSET`, `DATE`), the course encoder in `data/encoder/`, and a supplied extractor in
# `data/checkpoints/extractor/` used only if your training cell is not written. Nothing from Day 2.
#
# **Tasks**
# - [ ] 1 · Mask identifiers and prove none remain (6')
# - [ ] 2 · Spans to word labels to subword labels (8')
# - [ ] 3 · Fine-tune the token-classification head (8')
# - [ ] 4 · Entity-level F1 by type and language (6')
# - [ ] 5 · An error list: missed, extra, wrong boundary, wrong type (7')
# - [ ] ✱ Stretch · Add a rule for asset codes and compare it with the model on that type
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
from collections import Counter
import torch
from seqeval.metrics import classification_report, f1_score as entity_f1
from transformers import BertForTokenClassification
from transformers.utils import logging as hf_logging
import nlp_utils as U

hf_logging.set_verbosity_error()
TRAIN, TEST = U.load_requests("train"), U.load_requests("test")
TAGS = ["O"] + [f"{p}-{t}" for t in U.ENTITY_TYPES for p in ("B", "I")]
print(len(TRAIN), "train,", len(TEST), "test |", len(TAGS), "tags:", TAGS)
r = TRAIN[0]
print(r["text"], "\n", [(r["text"][s:e], k) for s, e, k in r["entities"]])

# %% [markdown]
# ## 1 · Mask identifiers first (6')
#
# Contact numbers and citizen file codes are personal data and are not entities the crew needs. They are masked
# before any training, so the extractor never learns them and the model files never hold them. Masking shortens
# the text, so every span after a mask must move.
#
# ✏️ **Exercise** · Write `mask_keep_spans(text, spans)`: replace each match of `PHONE` with `[PHONE]` and of
# `FILE` with `[FILE]`, and return the new text and the spans moved by the change in length before them.

# %%
PHONE = re.compile(r"\+[9٩]{3}[\s\d٠-٩]{9,14}[\d٠-٩]")
FILE = re.compile(r"CF-[\d٠-٩]{6}")


def mask_keep_spans(text: str, spans: list) -> tuple[str, list]:
    # BEGIN SOLUTION
    hits = [(m.start(), m.end(), "[PHONE]") for m in PHONE.finditer(text)] +            [(m.start(), m.end(), "[FILE]") for m in FILE.finditer(text)]
    moved = [[s, e, k] for s, e, k in spans]
    for s, e, rep in sorted(hits, reverse=True):  # right to left: earlier positions do not move yet
        text = text[:s] + rep + text[e:]
        for sp in moved:
            if sp[0] >= e:
                sp[0] += len(rep) - (e - s)
                sp[1] += len(rep) - (e - s)
    return text, moved
    # END SOLUTION


def prepare(rows):
    """Masked, normalised text and spans on it, for every row."""
    out = []
    for r in rows:
        text, spans = mask_keep_spans(r["text"], r["entities"])
        text, spans = U.normalise_with_spans(text, spans)
        out.append({**r, "text": text, "entities": spans})
    return out


# %%
try:
    t, sp = mask_keep_spans("Call +999 12 345 6789 about LP-1204 on Street 300, file CF-001234, District 4.",
                            [[28, 35, "ASSET"], [39, 49, "STREET"], [67, 77, "DIST"]])
    U.check(t == "Call [PHONE] about LP-1204 on Street 300, file [FILE], District 4." and
            [t[a:b] for a, b, _ in sp] == ["LP-1204", "Street 300", "District 4"], "mask_keep_spans: text masked, spans moved")
    P_TRAIN, P_TEST = prepare(TRAIN), prepare(TEST)
    U.check(not any(PHONE.search(r["text"]) or FILE.search(r["text"]) for r in P_TRAIN + P_TEST),
            f"no contact number or file code left in {len(P_TRAIN) + len(P_TEST)} requests")
    U.check(all(U.normalise(r["text"][s:e]) == p["text"][a:b] for r, p in zip(TRAIN + TEST, P_TRAIN + P_TEST)
                for (s, e, _), (a, b, _) in zip(r["entities"], p["entities"])), "every span still covers its words")
except NotImplementedError:
    def mask_keep_spans(text, spans):  # reference version, so the rest of the lab runs
        moved = [[s, e, k] for s, e, k in spans]
        for m in sorted(list(PHONE.finditer(text)) + list(FILE.finditer(text)), key=lambda m: -m.start()):
            rep = "[PHONE]" if m.re is PHONE else "[FILE]"
            text = text[:m.start()] + rep + text[m.end():]
            for sp in moved:
                if sp[0] >= m.end():
                    sp[0] += len(rep) - (m.end() - m.start())
                    sp[1] += len(rep) - (m.end() - m.start())
        return text, moved
    P_TRAIN, P_TEST = prepare(TRAIN), prepare(TEST)
    print("✏️ mask_keep_spans() is not written yet: a reference version stands in")

# %% [markdown]
# ## 2 · Spans to subword labels (8')
#
# The tokeniser splits words into pieces and reports, for each piece, its character offsets in the text. A piece
# that starts an entity gets `B-TYPE`, the other pieces inside it `I-TYPE`, every other piece `O`. `[CLS]` and
# `[SEP]` get `-100`, which the loss ignores.
#
# ✏️ **Exercise** · Write `bio_labels(offsets, spans)`: `offsets` is the list of `(start, end)` of each piece, with
# `(0, 0)` for the special tokens; return one tag index per piece (an index into `TAGS`, or -100).

# %%
TOK = U.hf_tokenizer()


def bio_labels(offsets: list, spans: list) -> list[int]:
    # BEGIN SOLUTION
    out = []
    for a, b in offsets:
        if a == b:
            out.append(-100)
            continue
        tag = "O"
        for s, e, kind in spans:
            if a < e and b > s:
                tag = ("B-" if a <= s else "I-") + kind
                break
        out.append(TAGS.index(tag))
    return out
    # END SOLUTION


def encode(rows):
    enc = TOK([r["text"] for r in rows], truncation=True, max_length=64, return_offsets_mapping=True)
    return enc, [list(map(tuple, o)) for o in enc["offset_mapping"]]


# %%
ENC_TR, OFF_TR = encode(P_TRAIN)
ENC_TE, OFF_TE = encode(P_TEST)
try:
    ex = P_TRAIN[0]
    lab = bio_labels(OFF_TR[0], ex["entities"])
    for piece, l in zip(TOK.convert_ids_to_tokens(ENC_TR["input_ids"][0]), lab):
        print(f"{piece:>12}  {TAGS[l] if l >= 0 else '-100'}")
    U.check(bio_labels([(0, 0), (0, 6), (7, 10), (0, 0)], [[0, 10, "STREET"]]) == [-100, 3, 4, -100], "bio_labels case")
    Y_TR = [bio_labels(o, r["entities"]) for o, r in zip(OFF_TR, P_TRAIN)]
    Y_TE = [bio_labels(o, r["entities"]) for o, r in zip(OFF_TE, P_TEST)]
except NotImplementedError:
    def bio_labels(offsets, spans):  # reference version, so the rest of the lab runs
        tags = []
        for a, b in offsets:
            hit = next((("B-" if a <= s else "I-") + k for s, e, k in spans if a < e and b > s), "O")
            tags.append(-100 if a == b else TAGS.index(hit))
        return tags
    Y_TR = [bio_labels(o, r["entities"]) for o, r in zip(OFF_TR, P_TRAIN)]
    Y_TE = [bio_labels(o, r["entities"]) for o, r in zip(OFF_TE, P_TEST)]
    print("✏️ bio_labels() is not written yet: a reference version stands in")
cut = sum(any(e > o[-2][1] for _, e, _ in r["entities"]) for o, r in zip(OFF_TE, P_TEST))
print("test requests with an entity cut off by the 64-piece limit:", cut)

# %% [markdown]
# 🔍 Look at how `[PHONE]` came out: `[UNK]` and single letters. The tokeniser never saw the mask in training. A
# production system adds such masks to the vocabulary as special tokens and trains their vectors.

# %% [markdown]
# ## 3 · Fine-tune the token-classification head (8')
#
# One linear layer on every token's vector predicts its tag; all the weights train. `batch()` pads a list of rows
# to the longest one (input ids with `[PAD]`, labels with -100).
#
# ✏️ **Exercise** · Write `train_tagger(epochs)`: load `BertForTokenClassification.from_pretrained(U.ENCODER_DIR,
# num_labels=len(TAGS))`, train it with `AdamW(lr=5e-4)` on shuffled batches of 32 training rows, print the mean
# loss of each epoch, and return the model in evaluation mode.

# %%
def batch(idx: list[int], enc, labels) -> dict:
    width = max(len(enc["input_ids"][i]) for i in idx)
    ids = torch.zeros(len(idx), width, dtype=torch.long)
    att = torch.zeros(len(idx), width, dtype=torch.long)
    lab = torch.full((len(idx), width), -100, dtype=torch.long)
    for row, i in enumerate(idx):
        n = len(enc["input_ids"][i])
        ids[row, :n] = torch.tensor(enc["input_ids"][i])
        att[row, :n] = 1
        lab[row, :n] = torch.tensor(labels[i])
    return {"input_ids": ids, "attention_mask": att, "labels": lab}


def train_tagger(epochs: int):
    # BEGIN SOLUTION
    U.set_seed(11)
    model = BertForTokenClassification.from_pretrained(str(U.ENCODER_DIR), num_labels=len(TAGS), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    model.train()
    for ep in range(epochs):
        perm, total = torch.randperm(len(P_TRAIN)).tolist(), 0.0
        for i in range(0, len(perm), 32):
            out = model(**batch(perm[i:i + 32], ENC_TR, Y_TR))
            opt.zero_grad()
            out.loss.backward()
            opt.step()
            total += out.loss.item() * len(perm[i:i + 32])
        print(f"epoch {ep + 1}: mean loss {total / len(perm):.3f}")
    return model.eval()
    # END SOLUTION


# %%
with U.Timer() as t:
    try:
        TAGGER = train_tagger(U.pick(6, 2))
    except NotImplementedError:
        TAGGER = BertForTokenClassification.from_pretrained(str(U.DATA / "checkpoints" / "extractor"),
                                                            dtype=torch.float32).eval()
        print("✏️ train_tagger() is not written yet: the supplied extractor stands in")
print(f"took {t.ms / 1000:.0f} s on this machine (machine dependent)")

# %% [markdown]
# ## 4 · Entity-level F1 (6')
#
# A token-level score counts every `O` it gets right and looks excellent. The entity-level score counts an entity
# as found only when its type and both its boundaries are right.

# %%
def predict_tags(rows, enc):
    dummy = [[0] * len(x) for x in enc["input_ids"]]
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            idx = list(range(i, min(i + 64, len(rows))))
            b = batch(idx, enc, dummy)
            logits = TAGGER(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            for row, j in enumerate(idx):
                out.append([TAGS[k] for k in logits[row, :len(enc["input_ids"][j])].argmax(-1).tolist()])
    return out


PRED = predict_tags(P_TEST, ENC_TE)
GOLD = [[TAGS[k] if k >= 0 else "O" for k in y] for y in Y_TE]
strip = lambda seqs: [s[1:-1] for s in seqs]  # drop [CLS] and [SEP]
tok_acc = sum(g == p for G, P in zip(strip(GOLD), strip(PRED)) for g, p in zip(G, P)) / sum(len(g) for g in strip(GOLD))
REPORT = classification_report(strip(GOLD), strip(PRED), output_dict=True, zero_division=0)
F1 = {"token_accuracy": U.r4(tok_acc), "entity_f1": U.r4(entity_f1(strip(GOLD), strip(PRED)))}
F1.update({k: U.r4(REPORT[k]["f1-score"]) for k in U.ENTITY_TYPES})
for v in ("en", "msa", "gulf"):
    idx = [i for i, r in enumerate(P_TEST) if r["variety"] == v]
    F1[v] = U.r4(entity_f1([strip(GOLD)[i] for i in idx], [strip(PRED)[i] for i in idx]))
print(F1)
U.save_json(U.artifacts("D3_1") / "scores.json", {"variant": U.VARIANT, "scores": F1})

# %% [markdown]
# 🔍 Compare token accuracy with entity F1. Which one would you put in the model card, and why?

# %% [markdown]
# ## 5 · The error list (7')
#
# ✏️ **Exercise** · Write `spans_from_tags(tags, offsets)` (turn a tag sequence back into character spans; an
# `I-` tag that does not continue an entity of its type starts one) and `errors(gold, pred)`: for each predicted
# span that is not exactly a gold span, `extra` (no overlap with any gold span), `boundary` (overlaps a gold span of
# its type) or `type` (overlaps a gold span of another type); and `missed` for each gold span that no prediction
# overlaps. Return a list of `(kind, gold_span_or_None, pred_span_or_None)`.

# %%
def spans_from_tags(tags: list[str], offsets: list) -> list:
    # BEGIN SOLUTION
    spans, cur = [], None
    for tag, (a, b) in zip(tags, offsets):
        if a == b or tag == "O":
            if cur:
                spans.append(cur)
            cur = None
            continue
        pre, kind = tag.split("-", 1)
        if pre == "I" and cur and cur[2] == kind:
            cur[1] = b
        else:
            if cur:
                spans.append(cur)
            cur = [a, b, kind]
    if cur:
        spans.append(cur)
    return spans
    # END SOLUTION


def errors(gold: list, pred: list) -> list:
    # BEGIN SOLUTION
    out = []
    overlap = lambda x, y: x[0] < y[1] and y[0] < x[1]
    for p in pred:
        if p in gold:
            continue
        hits = [g for g in gold if overlap(g, p)]
        if not hits:
            out.append(("extra", None, p))
        elif any(g[2] == p[2] for g in hits):
            out.append(("boundary", next(g for g in hits if g[2] == p[2]), p))
        else:
            out.append(("type", hits[0], p))
    for g in gold:
        if not any(overlap(g, p) for p in pred):
            out.append(("missed", g, None))
    return out
    # END SOLUTION


# %%
try:
    ERR = []
    for r, tags, off in zip(P_TEST, PRED, OFF_TE):
        for kind, g, p in errors([list(x) for x in r["entities"]], spans_from_tags(tags, off)):
            ERR.append({"id": r["id"], "variety": r["variety"], "kind": kind,
                        "gold": f"{r['text'][g[0]:g[1]]} ({g[2]})" if g else "",
                        "pred": f"{r['text'][p[0]:p[1]]} ({p[2]})" if p else ""})
    print("errors by kind:", Counter(e["kind"] for e in ERR))
    print("errors by variety:", Counter(e["variety"] for e in ERR))
    for e in random.Random(U.seed(5)).sample(ERR, min(8, len(ERR))):
        print(f"{e['id']}  {e['kind']:<8}  gold: {e['gold']:<28}  predicted: {e['pred']}")
    U.save_json(U.artifacts("D3_1") / "errors.json", ERR)
except NotImplementedError:
    print("✏️ spans_from_tags() or errors() is not written yet")

# %% [markdown]
# 🔍 Read your eight errors. Which are the model's fault, which are the labels' (a span the annotation drew
# differently), and which would a decoy number such as "reported 4 times" explain?

# %% [markdown]
# ## ✱ Stretch · A rule for asset codes
#
# Asset codes have a fixed shape: `LP-`, `WC-`, `MH-` or `TS-` and four digits. Write the regular expression, score
# it on the `ASSET` type with the same entity-level rules, and say when a rule beats a model and when it does not.

# %% [markdown]
# ## Checkpoint
#
# 1. Why give `-100` to `[CLS]` and `[SEP]` rather than `O`?
#    <details><summary>Answer</summary>They are not words of the request; -100 keeps them out of the loss and the scores.</details>
# 2. A prediction covers "Street 44" where the gold span is "Street 441". Which error kind is it, and does it count
#    as found at entity level?
#    <details><summary>Answer</summary>Wrong boundary; it does not count: entity level needs both boundaries and the type.</details>
# 3. Why mask before training rather than at the service only?
#    <details><summary>Answer</summary>A model can memorise what it trains on; masked data keeps identifiers out of its weights and logs.</details>
#
# **Carry forward.** `artifacts/D3_1/`. Lab 3.4 serves the supplied extractor, not this run.

# %% [markdown]
# ## Lab note (graded)
#
# Copy `lab_note_template.md` and fill it for Lab 3.1: your variant, token accuracy and entity F1, F1 by type and
# by language, your error counts by kind, and three of your errors with the cause you assign to each.
