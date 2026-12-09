"""Score a service's predictions against a labelled file.

    cd labs
    uv run python capstone/score.py predictions.jsonl capstone/data/next_month.jsonl

predictions.jsonl has one line per request:
    {"id": "N-0001", "department": "LIGHT", "entities": [{"type": "STREET", "text": "Street 215"}]}

The labelled file is next_month.jsonl, the test split of data/requests.jsonl, or the key of a held-out
slice the assessor holds. Routing: macro F1 over the departments present, per department and per
variety; a prediction of REVIEW (sent to a person) counts as wrong. Extraction: an entity counts as
found when its type and its normalised text both match a labelled entity of the same request.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))
import nlp_utils as U  # noqa: E402


def read(path: str) -> dict:
    rows = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
    return rows


def f1(tp: int, fp: int, fn: int) -> float:
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def routing(gold: dict, pred: dict, ids: list[str]) -> dict:
    present = [d for d in U.DEPTS if any(gold[i]["label"] == d for i in ids)]
    per = {}
    for d in present:
        tp = sum(gold[i]["label"] == d and pred[i]["department"] == d for i in ids)
        fp = sum(gold[i]["label"] != d and pred[i]["department"] == d for i in ids)
        fn = sum(gold[i]["label"] == d and pred[i]["department"] != d for i in ids)
        per[d] = round(f1(tp, fp, fn), 4)
    return {"macro_f1": round(sum(per.values()) / len(per), 4) if per else 0.0, "per_department": per}


def entities(gold: dict, pred: dict, ids: list[str], kind: str | None = None) -> float:
    tp = fp = fn = 0
    for i in ids:
        g = Counter((t, U.normalise(gold[i]["text"][s:e])) for s, e, t in gold[i]["entities"] if kind in (None, t))
        p = Counter((e["type"], U.normalise(e["text"])) for e in pred[i].get("entities", []) if kind in (None, e["type"]))
        hit = sum((g & p).values())
        tp, fp, fn = tp + hit, fp + sum(p.values()) - hit, fn + sum(g.values()) - hit
    return round(f1(tp, fp, fn), 4)


def main(pred_path: str, gold_path: str) -> dict:
    gold, pred = read(gold_path), read(pred_path)
    missing = [i for i in gold if i not in pred]
    if missing:
        raise SystemExit(f"{len(missing)} requests have no prediction, for example {missing[0]}")
    ids = list(gold)
    out = {"n": len(ids), "routing": routing(gold, pred, ids),
           "review_share": round(sum(pred[i]["department"] == "REVIEW" for i in ids) / len(ids), 4),
           "entity_f1": entities(gold, pred, ids), "by_variety": {}, "entity_f1_by_type": {}}
    for v in ("en", "msa", "gulf"):
        sub = [i for i in ids if gold[i]["variety"] == v]
        if sub:
            out["by_variety"][v] = {"n": len(sub), "routing_macro_f1": routing(gold, pred, sub)["macro_f1"],
                                    "entity_f1": entities(gold, pred, sub)}
    for t in U.ENTITY_TYPES:
        out["entity_f1_by_type"][t] = entities(gold, pred, ids, t)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(json.dumps(main(sys.argv[1], sys.argv[2]), indent=1))
