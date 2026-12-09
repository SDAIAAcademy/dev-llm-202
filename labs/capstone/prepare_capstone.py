"""Write next month's synthetic requests for the capstone: labs/capstone/data/next_month.jsonl.

    cd labs
    uv run python capstone/prepare_capstone.py

Same generator as labs/data/, another seed and another month. More Gulf-dialect requests than in the
training month, and new citizen files, so indirect phrasings occur too. Every row carries its
department and entity spans, so you can score your service on it. The assessor's held-out slices
at the defence come from yet another seed that is not published.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))
import prepare_data as G  # noqa: E402

SEED = 20273
N = 600
OUT = Path(__file__).resolve().parent / "data" / "next_month.jsonl"


def main() -> None:
    _, _, requests = G.build(seed=SEED, n_requests=N, variety_weights=(3, 3, 4))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    keys = ["id", "created", "lang", "variety", "phrasing", "text", "label", "entities"]
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        for i, r in enumerate(requests):
            row = {"id": f"N-{i + 1:04d}", "created": r["created"].replace("2027-02-", "2027-03-"),
                   "lang": "en" if r["variety"] == "en" else "ar", "variety": r["variety"],
                   "phrasing": r["phrasing"], "text": r["text"], "label": r["dept"],
                   "entities": [list(s) for s in r["entities"]]}
            fh.write(json.dumps({k: row[k] for k in keys}, ensure_ascii=False) + "\n")
    print(f"wrote {N} requests to capstone/data/next_month.jsonl")


if __name__ == "__main__":
    main()
