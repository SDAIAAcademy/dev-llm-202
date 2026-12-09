"""Predictions of the course's supplied router and extractor for a file of requests: the starting
point your capstone service must document and improve on.

    cd labs
    uv run python capstone/supplied_predictions.py capstone/data/next_month.jsonl supplied.jsonl
    uv run python capstone/score.py supplied.jsonl capstone/data/next_month.jsonl

Reads only the id and text of each request. Masks contact numbers and file codes, normalises, routes
(below 0.6 confidence the department is REVIEW) and extracts, as in Lab 3.4.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch
from transformers import BertForSequenceClassification, BertForTokenClassification
from transformers.utils import logging as hf_logging

LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))
import nlp_utils as U  # noqa: E402

hf_logging.set_verbosity_error()
PHONE = re.compile(r"\+[9٩]{3}[\s\d٠-٩]{9,14}[\d٠-٩]")
FILE = re.compile(r"CF-[\d٠-٩]{6}")
REVIEW_BELOW = 0.6


def spans_from_tags(tags, offsets):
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


def main(src: str, dst: str) -> None:
    tok = U.hf_tokenizer()
    ck = U.DATA / "checkpoints"
    router = BertForSequenceClassification.from_pretrained(str(ck / "router"), dtype=torch.float32).eval()
    extractor = BertForTokenClassification.from_pretrained(str(ck / "extractor"), dtype=torch.float32).eval()
    tags = [extractor.config.id2label[i] for i in range(extractor.config.num_labels)]
    rows = U.read_jsonl(Path(src))
    with open(dst, "w", encoding="utf-8", newline="\n") as fh, torch.no_grad():
        for r in rows:
            clean = U.normalise(FILE.sub("[FILE]", PHONE.sub("[PHONE]", r["text"])))
            enc = tok(clean, truncation=True, max_length=64, return_offsets_mapping=True, return_tensors="pt")
            offsets = [tuple(o) for o in enc.pop("offset_mapping")[0].tolist()]
            probs = router(**enc).logits.softmax(-1)[0]
            seq = [tags[k] for k in extractor(**enc).logits[0].argmax(-1).tolist()]
            dept = router.config.id2label[int(probs.argmax())] if probs.max().item() >= REVIEW_BELOW else "REVIEW"
            ents = [{"type": k, "text": clean[a:b]} for a, b, k in spans_from_tags(seq, offsets)]
            fh.write(json.dumps({"id": r["id"], "department": dept, "entities": ents}, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} predictions to {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
