"""Write the files the labs fall back on: reference results (data/reference/) and the supplied
checkpoints (data/checkpoints/). Run by the course authors from labs/, in full mode, variant 0:

    uv run python _tools/make_reference.py prompted      # after Lab 2.3 ran with DLL_PROMPT_ALL=1,
                                                         # DLL_LLM_MIN_INTERVAL=46 (the free endpoint's limit)
                                                         # and then DLL_LLM_PROVIDER=cache (answered rows only)
    uv run python _tools/make_reference.py checkpoints   # trains the router (Lab 2.4) and extractor (Lab 3.1)
    uv run python _tools/make_reference.py references    # every other reference result

Each step runs the lab's own source (with its solutions) and saves what the lab computed, so a
reference file is always the output of the code participants see in labs/solutions/.
"""
from __future__ import annotations

import json
import os
import runpy
import sys
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
os.chdir(LABS)
sys.path.insert(0, str(LABS))
os.environ["DLL_VARIANT"] = "0"
os.environ.pop("DLL_QUICK", None)
import nlp_utils as U  # noqa: E402


def run(name: str) -> dict:
    print(f"--- running _src/{name}.py", flush=True)
    return runpy.run_path(str(LABS / "_src" / f"{name}.py"), run_name="__main__")


def prompted() -> None:
    art = json.loads((LABS / "artifacts" / "D2_3" / "prompted.json").read_text(encoding="utf-8"))
    test = U.load_requests("test")
    assert not any(x["source"] in ("standin", "missing") for x in art["runs"]), "stand-in or missing answers: run again"
    for d in U.DEPTS:  # floor: 15 answered requests per department, or all of a smaller one
        have = sum(x["label"] == d for x in art["runs"])
        assert have >= min(15, sum(r["label"] == d for r in test)), f"{d}: only {have} answered"
    print(len(art["runs"]), "of", len(test), "test requests answered by the hosted model")
    runs = [{k: x[k] for k in ("id", "answer", "pred", "source", "model", "prompt_tokens", "completion_tokens", "ms")}
            for x in art["runs"]]
    U.save_reference("D2_3_prompted", {"note": f"The course's run of the Lab 2.3 prompt on {len(runs)} of the "
                                               f"{len(test)} test requests, departments taken in turn; ms is the time of "
                                               "the original network call (machine and network dependent).",
                                       "scores": art["scores"], "runs": runs})


def save_checkpoint(model, name: str, labels: list[str]) -> None:
    model.config.id2label = dict(enumerate(labels))
    model.config.label2id = {k: i for i, k in enumerate(labels)}
    out = U.DATA / "checkpoints" / name
    out.mkdir(parents=True, exist_ok=True)
    model.half().save_pretrained(str(out), safe_serialization=True)
    print("saved", out.relative_to(LABS))


def checkpoints() -> None:
    g = run("D2_4_three_ways")
    save_checkpoint(g["ROUTER"], "router", U.DEPTS)
    g = run("D3_1_entities")
    save_checkpoint(g["TAGGER"], "extractor", g["TAGS"])


def references() -> None:
    g = run("D1_1_tokenisers")
    U.save_reference("D1_1_counts", g["counts"])
    U.save_reference("D1_1_fertility", g["FERT"])
    U.save_reference("D1_1_ratio", g["RATIO"])
    U.save_reference("D1_1_worst", [list(x) for x in g["WORST"]])
    g = run("D1_2_normalise")
    U.save_reference("D1_2_stats", {"before": g["BEFORE"], "after": g["AFTER"]})
    U.save_reference("D1_2_duplicates", g["DUP"])
    g = run("D1_3_semantic_search")
    U.save_reference("D1_3_recall", g["RECALL"])
    g = run("D2_1_checkpoint")
    U.save_reference("D2_1_params", g["BY_HAND"])
    U.save_reference("D2_1_memory", g["MEM"])
    U.save_reference("D2_1_limits", g["LIM"])
    g = run("D2_2_baselines")
    U.save_reference("D2_2_predictions", {k: list(map(str, g["RESULTS"][k])) for k in ("tfidf words", "tfidf characters")})
    U.save_reference("D2_2_table", g["TABLE"])
    g = run("D3_2_lora")
    U.save_reference("D3_2_lora", {"rank": g["RANK"], "runs": g["RUN"]})


if __name__ == "__main__":
    steps = {"prompted": prompted, "checkpoints": checkpoints, "references": references}
    for arg in sys.argv[1:] or ["references"]:
        steps[arg]()
