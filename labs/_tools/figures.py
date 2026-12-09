"""Every statistic quoted on the slides, computed from the course run.

    cd labs
    uv run python _tools/figures.py

Reads the reference files in data/reference/ (the course run, variant 0) and, for the labs that have no
reference file, the artifacts the solution notebooks write in artifacts/ (run them first, in full mode).
Prints one block per debrief slide, with the slide id, so that each number on a slide can be traced here.
Latency and training times are machine dependent; every other figure is reproducible from the seed.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
REF, ART = LABS / "data" / "reference", LABS / "artifacts"


def load(name: str, artifact: str | None = None) -> dict | None:
    for path in ([REF / f"{name}.json"] + ([ART / artifact] if artifact else [])):
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    print(f"  (missing: {name}; run the solution notebook first)")
    return None


def head(slide: str) -> None:
    print(f"\n== {slide}")


def main() -> None:
    head("day1 debrief-tokens (Lab 1.1)")
    t = load("D1_1_tokens", "D1_1/tokens.json")
    if t:
        for k, v in t["fertility"].items():
            print(f"  tokens per word, {k}: " + ", ".join(f"{x} {y:.2f}" for x, y in v.items()))
        for k, v in t["cost_ratio"].items():
            print(f"  cost per request against English, {k}: " + ", ".join(f"{x} {y:.2f}" for x, y in v.items()))

    head("day1 debrief-normalise (Lab 1.2)")
    n = load("D1_2_stats", "D1_2/normalise.json")
    if n and "before" in n:
        b, a = n["before"], n["after"]
        print(f"  vocabulary {b['vocab']} -> {a['vocab']} ({a['vocab'] / b['vocab']:.0%} of before)")
        print(f"  tokens {b['tokens']} -> {a['tokens']} ({1 - a['tokens'] / b['tokens']:.0%} fewer)")
        dup = load("D1_2_duplicates")
        if dup:
            print(f"  exact duplicates {dup['before']} -> {dup['after']}")

    head("day1 debrief-search (Lab 1.3)")
    r = load("D1_3_recall", "D1_3/recall.json")
    if r:
        r = r.get("recall_at_10", r)
        for k, v in r.items():
            print(f"  recall at ten, {k}: " + ", ".join(f"{x} {y:.3f}" for x, y in v.items()))
        a, b = list(r.values())[:2]
        print(f"  encoder against TF-IDF in Arabic: {b['ar'] / a['ar']:.1f} times")

    head("day2 debrief-trace (Lab 1.4)")
    tr = load("D1_4_trace", "D1_4/trace.json")
    if tr:
        print(f"  Arabic request: {len(tr['tokens_ar'])} tokens with [CLS] and [SEP]; cosine en-ar {tr['cosine_en_ar']:.2f}")

    head("day2 debrief-checkpoint (Lab 2.1)")
    p, m, lim = load("D2_1_params"), load("D2_1_memory"), load("D2_1_limits")
    if p and m and lim:
        print(f"  parameters {p['total']:,}; embeddings {p['embeddings'] / p['total']:.0%}")
        print("  memory MB: " + ", ".join(f"{k} {v:.2f}" for k, v in m.items()))
        print(f"  Gulf share {lim['gulf_share']:.1%}; Arabic requests with Arabic-Indic digits "
              f"{lim['indic_digit_share']:.1%}; longest request {lim['longest_tokens']} tokens")
    print(f"  slide number-formats: 1e9 parameters = " + ", ".join(f"{b} bytes {1e9 * b / 1e9:g} GB" for b in (4, 2, 1, 0.5, 16)))

    head("day2 debrief-baselines (Lab 2.2)")
    bt = load("D2_2_table")
    if bt:
        for k, v in bt.items():
            macro = sum(v[d] for d in ("ROADS", "LIGHT", "WASTE", "PARKS", "DRAIN", "BUILD", "FOOD", "SIGNS")) / 8
            print(f"  {k:<17} macro {macro:.3f} | en {v['en']:.2f} msa {v['msa']:.2f} gulf {v['gulf']:.2f}")

    head("day2 f1-by-hand (worked example on the slide)")
    tp, fp, fn = 24, 6, 16
    pr, rc = tp / (tp + fp), tp / (tp + fn)
    print(f"  precision {pr:.2f}, recall {rc:.2f}, F1 {2 * pr * rc / (pr + rc):.2f} = 2TP/(2TP+FP+FN) {2 * tp / (2 * tp + fp + fn):.2f}")

    head("day2 debrief-prompted (Lab 2.3)")
    pp = load("D2_3_prompted")
    if pp:
        runs = pp["runs"]
        src = {}
        for x in runs:
            src[x["source"]] = src.get(x["source"], 0) + 1
        print(f"  {len(runs)} answers by source {src}; unknown {sum(x['pred'] == 'UNKNOWN' for x in runs)}")
        print("  scores: " + json.dumps(pp.get("scores", {})))

    head("day3 debrief-three-ways (Lab 2.4)")
    tw = load("D2_4_three_ways", "D2_4/three_ways.json")
    if tw:
        print(f"  near-duplicates {tw['leak']}; character baseline macro F1 by split {tw['f1_by_split']}")
        for k, v in tw["scores"].items():
            print(f"  {k:<30} macro {v['macro']:.3f} en {v.get('en', 0):.2f} msa {v.get('msa', 0):.2f} "
                  f"gulf {v.get('gulf', 0):.2f} direct {v.get('direct', 0):.2f} indirect {v.get('indirect', 0):.2f}")
        print("  median ms (machine dependent): " + json.dumps(tw["median_ms"]))

    head("day3 debrief-entities (Lab 3.1)")
    sc = load("D3_1_scores", "D3_1/scores.json")
    er = load("D3_1_errors", "D3_1/errors.json")
    if sc:
        print("  " + json.dumps(sc.get("scores", sc)))
    if er:
        kinds, extra_types = {}, {}
        for e in er:
            kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
            if e["kind"] == "extra":
                t_ = e["pred"].rsplit("(", 1)[-1].rstrip(")")
                extra_types[t_] = extra_types.get(t_, 0) + 1
        print(f"  errors by kind {kinds}; extra by type {extra_types}")

    head("day3 lora (worked example) and debrief-lora (Lab 3.2)")
    print(f"  768 x 768 = {768 * 768:,}; rank 8: 8 x (768 + 768) = {8 * 1536:,}")
    lo = load("D3_2_lora")
    if lo:
        a, f = lo["runs"]["adapter r=8"], lo["runs"]["full fine-tuning"]
        ga, gf = a["grad_bytes"] + a["optimiser_bytes"], f["grad_bytes"] + f["optimiser_bytes"]
        print(f"  trainable {a['trainable']:,} against {f['trainable']:,} ({a['trainable'] / f['trainable']:.1%})")
        print(f"  gradients + Adam {ga / 1e6:.2f} MB against {gf / 1e6:.2f} MB ({gf / ga:.0f}-fold)")
        print(f"  shipped {a['shipped_bytes'] / 1e6:.2f} MB against {f['shipped_bytes'] / 1e6:.2f} MB")
        print(f"  macro F1 {a['macro_f1']:.3f} against {f['macro_f1']:.3f} (gap {a['macro_f1'] - f['macro_f1']:.3f})")
        share = a["trainable"] / f["trainable"]
        print(f"  1e9 parameters: full {16 * 1e9 / 1e9:.0f} GB of weights, gradients and Adam; "
              f"adapter gradients + Adam {12 * share * 1e9 / 1e9:.2f} GB ({share * 1e9 / 1e6:.0f} million trained)")

    head("day3 blockwise-quantisation (worked example)")
    block = [0.21, -0.07, 0.02, -0.14]
    s = max(abs(x) for x in block) / 7
    codes = [max(-7, min(7, round(x / s))) for x in block]
    print(f"  scale {s:.2f}; divided {[round(x / s, 2) for x in block]}; codes {codes}; back {[round(c * s, 2) for c in codes]}")
    print(f"  bytes per weight, block 64: {0.5 + 2 / 64:.3f}; 3e9 parameters: 16 bytes {48:.0f} GB, "
          f"float16 {3 * 2:.0f} GB, 4-bit {3 * (0.5 + 2 / 64):.1f} GB")

    head("day3 debrief-qlora (Lab 3.3)")
    bd = load("D3_3_budget", "D3_3/budget.json")
    if bd and lo:
        for k, v in bd["errors"].items():
            print(f"  block {k}: mean error {v['mean']:.4f}, bytes per weight {v['bytes_per_weight']:.3f}")
        print(f"  4-bit adapter macro {bd['run']['macro_f1']:.3f} against float32 adapter {lo['runs']['adapter r=8']['macro_f1']:.3f} "
              f"(gap {lo['runs']['adapter r=8']['macro_f1'] - bd['run']['macro_f1']:.3f})")
        print("  plan GB: " + json.dumps(bd["plan_gb"]))

    head("capstone debrief-service (Lab 3.4)")
    sv = load("D3_4_service", "D3_4/service.json")
    if sv:
        lat, res = sv["latency"], sv["results"]
        print(f"  p50 {lat['p50_ms']:.0f} ms, p95 {lat['p95_ms']:.0f} ms over {lat['n']} (machine dependent)")
        print(f"  macro F1 {res['macro_f1']:.2f}; sent to a person {res['review_share']:.0%}; by variety {res['by_variety']}")
    print(f"\nlatency example on the day3 latency slide: nearest rank of 0.95 for n=300 is {math.ceil(0.95 * 300)}")


if __name__ == "__main__":
    sys.exit(main())
