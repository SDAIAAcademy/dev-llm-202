"""Shared helpers of the DEV-LLM-202 labs: loading the case data, quick mode, the participant's
variant, the reference results of the safety nets, the course encoder and small timing tools.

Quick mode:  DLL_QUICK=1 makes every lab use fewer rows and fewer training steps.
Variant:     DLL_VARIANT=<number your trainer gives you> changes the seeds of training and of the
             samples you inspect, so your graded lab notes report your own run. 0 is the default
             and reproduces the figures on the slides.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

LABS = Path(__file__).resolve().parent
DATA = LABS / "data"
ENCODER_DIR = DATA / "encoder"
TOKENIZERS_DIR = DATA / "tokenizers"
REFERENCE_DIR = DATA / "reference"
DEPTS = ["ROADS", "LIGHT", "WASTE", "PARKS", "DRAIN", "BUILD", "FOOD", "SIGNS"]
ENTITY_TYPES = ["DIST", "STREET", "LANDMARK", "ASSET", "DATE"]

# Windows consoles may not print Arabic in their default code page
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

QUICK = os.environ.get("DLL_QUICK", "") not in ("", "0")
VARIANT = int(os.environ.get("DLL_VARIANT", "0") or 0)


def pick(full, quick):
    """The full value, or the small one in quick mode."""
    return quick if QUICK else full


def seed(base: int = 0) -> int:
    """A seed that depends on the participant's variant. Variant 0 reproduces the slides."""
    return base + 1000 * VARIANT


def set_seed(base: int = 0) -> int:
    s = seed(base)
    random.seed(s)
    try:
        import numpy as np
        np.random.seed(s)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(s)
    except ImportError:
        pass
    return s


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_requests(split: str | None = None) -> list[dict]:
    rows = read_jsonl(DATA / "requests.jsonl")
    return [r for r in rows if split is None or r["split"] == split]


def load_queries() -> list[dict]:
    return read_jsonl(DATA / "queries.jsonl")


def load_parallel() -> list[dict]:
    return read_jsonl(DATA / "parallel.jsonl")


def departments() -> dict:
    return json.loads((DATA / "departments.json").read_text(encoding="utf-8"))


def reference(name: str):
    """The reference result a safety net falls back on (variant 0)."""
    return json.loads((REFERENCE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def save_reference(name: str, value) -> None:
    """Used by the course's own tools to write the safety-net files."""
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    with open(REFERENCE_DIR / f"{name}.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(value, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


def check(ok, what: str) -> None:
    """Print a tick for a check that holds; stop the run when it does not."""
    if not ok:
        raise AssertionError(f"check failed: {what}")
    print(f"✓ {what}")


def artifacts(lab: str) -> Path:
    """labs/artifacts/<lab>/, where a lab saves what a later lab or your lab note reuses."""
    d = LABS / "artifacts" / lab
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(path: Path, value) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(value, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


def r4(x: float) -> float:
    """Round a measured figure before it is printed or saved (no long digit runs in outputs)."""
    return round(float(x), 4)


# ---------------------------------------------------------------- Arabic normalisation (reference)
# Lab 1.2 builds this step by step; later labs import the finished version from here.
_DIACRITICS = "ًٌٍَُِّْٰ"
_TATWEEL = "ـ"
_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_LETTERS = str.maketrans("أإآٱةى", "ااااهي")


def normalise(text: str) -> str:
    """The course's normalisation: no diacritics or tatweel, one alef, ta marbuta written as ha,
    alef maqsura as ya, Western digits, single spaces. The course encoder was trained on text cleaned
    this way, so every lab that uses the encoder calls it first."""
    text = "".join(ch for ch in text if ch not in _DIACRITICS and ch != _TATWEEL)
    text = text.translate(_INDIC).translate(_LETTERS)
    return " ".join(text.split())


def normalise_with_spans(text: str, spans: list) -> tuple[str, list]:
    """normalise(text), with entity spans [start, end, type] moved to the new character positions."""
    kept = [(ch, i) for i, ch in enumerate(text) if ch not in _DIACRITICS and ch != _TATWEEL]
    chars = "".join(c for c, _ in kept).translate(_INDIC).translate(_LETTERS)
    out, pos, prev_space = [], [], True
    for c, (_, i) in zip(chars, kept):
        if c.isspace():
            if not prev_space:
                out.append(" ")
                pos.append(i)
            prev_space = True
        else:
            out.append(c)
            pos.append(i)
            prev_space = False
    if out and out[-1] == " ":
        out.pop()
        pos.pop()
    moved = []
    for s, e, kind in spans:
        inside = [k for k, p in enumerate(pos) if s <= p < e]
        if inside:
            moved.append([inside[0], inside[-1] + 1, kind])
    return "".join(out), moved


# ---------------------------------------------------------------- the course encoder
def load_tokenizer(name: str = "bilingual"):
    """A tokeniser from data/tokenizers/ (bilingual: the course encoder's; en_only: English only)."""
    from tokenizers import Tokenizer
    path = ENCODER_DIR / "tokenizer.json" if name == "bilingual" else TOKENIZERS_DIR / f"{name}.json"
    tok = Tokenizer.from_file(str(path))
    tok.no_truncation()  # the saved file cuts at 48 pieces for the encoder; counting must not
    return tok


def hf_tokenizer():
    """The course encoder's tokeniser wrapped for Transformers."""
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=str(ENCODER_DIR / "tokenizer.json"),
                                  unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                  sep_token="[SEP]", mask_token="[MASK]")
    tok.model_max_length = 64
    return tok


def load_encoder(kind: str = "base"):
    """The course's small encoder in float32 on the processor: kind 'base' (a BertModel) or 'mlm'."""
    import torch
    from transformers import BertForMaskedLM, BertModel
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()  # no load report for the heads the course does not use
    extra = {} if kind == "mlm" else {"add_pooling_layer": False}
    cls = BertForMaskedLM if kind == "mlm" else BertModel
    model = cls.from_pretrained(str(ENCODER_DIR), dtype=torch.float32, attn_implementation="eager", **extra)
    model.eval()
    return model


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Timer:
    """with Timer() as t: ...; t.ms is the elapsed time in milliseconds (machine dependent)."""

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self.t0) * 1000.0
        return False


def mean_pool(hidden, mask):
    """Average the token vectors of each text, ignoring padding."""
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)


def encode(texts: list[str], model=None, tok=None, batch: int = 128, normalised: bool = False):
    """One vector per text from the course encoder: normalise, tokenise, mean-pool, unit length."""
    import numpy as np
    import torch
    model = model or load_encoder()
    tok = tok or hf_tokenizer()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch] if normalised else [normalise(t) for t in texts[i:i + batch]]
            enc = tok(chunk, padding=True, truncation=True, return_tensors="pt")
            h = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
            v = torch.nn.functional.normalize(mean_pool(h, enc["attention_mask"]), dim=-1)
            out.append(v.numpy())
    return np.vstack(out).astype("float32")
