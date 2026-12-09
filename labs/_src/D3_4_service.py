# %% [markdown]
# # Lab 3.4 · Serve, time and document the service
#
# Day 3 · Session 4 (CPU latency and a demo) · 35 min. Added lab (beyond the catalog's lab list), and the start of
# the capstone. AI tutor: an assistant may explain, not write your code.
#
# The intake desk wants one call that takes a request and returns the department and the entities, fast enough on
# an ordinary processor, behind a small web service with a page staff can try, and a model card that says where it
# works and where it does not.
#
# **Reference state.** The supplied router (`data/checkpoints/router/`) and extractor
# (`data/checkpoints/extractor/`), both trained by the course on the training split with the code of Labs 2.4 and
# 3.1, and the test split. Nothing from earlier labs is needed.
#
# **Tasks**
# - [ ] 1 · One predict function: route and extract (6')
# - [ ] 2 · Median and 95th percentile latency against the target (7')
# - [ ] 3 · A small web service with a demo page (8')
# - [ ] 4 · A smoke test through the service (5')
# - [ ] 5 · The model card: results by class and language (9')
# - [ ] ✱ Stretch · Batch requests and measure throughput against latency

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
import re
import statistics
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch
from sklearn.metrics import f1_score
from transformers import BertForSequenceClassification, BertForTokenClassification
from transformers.utils import logging as hf_logging
import nlp_utils as U

hf_logging.set_verbosity_error()
torch.set_num_threads(1)  # one request, one processor thread: closer to a small shared server
TEST = U.load_requests("test")
TOK = U.hf_tokenizer()
CK = U.DATA / "checkpoints"
ROUTER = BertForSequenceClassification.from_pretrained(str(CK / "router"), dtype=torch.float32).eval()
EXTRACTOR = BertForTokenClassification.from_pretrained(str(CK / "extractor"), dtype=torch.float32).eval()
TAGS = [EXTRACTOR.config.id2label[i] for i in range(EXTRACTOR.config.num_labels)]
PHONE = re.compile(r"\+[9٩]{3}[\s\d٠-٩]{9,14}[\d٠-٩]")
FILE = re.compile(r"CF-[\d٠-٩]{6}")
REVIEW_BELOW = 0.6  # below this confidence a person routes the request
print("router labels:", [ROUTER.config.id2label[i] for i in range(8)], "| tags:", len(TAGS))

# %% [markdown]
# ## 1 · One predict function (6')
#
# ✏️ **Exercise** · Write `predict(text)`. Mask contact numbers and file codes first, then normalise. Route with
# the router (softmax over its logits; the department is the most likely label and `confidence` its probability;
# below `REVIEW_BELOW` the department is `"REVIEW"`, meaning a person decides). Extract with the extractor and
# `spans_from_tags` (given). Return `{"department", "confidence", "entities": [{"type", "text"}], "text"}`, where
# `text` is the masked, normalised text the models saw.

# %%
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


def predict(text: str) -> dict:
    # BEGIN SOLUTION
    clean = U.normalise(FILE.sub("[FILE]", PHONE.sub("[PHONE]", text)))
    enc = TOK(clean, truncation=True, max_length=64, return_offsets_mapping=True, return_tensors="pt")
    offsets = [tuple(o) for o in enc.pop("offset_mapping")[0].tolist()]
    with torch.no_grad():
        probs = ROUTER(**enc).logits.softmax(-1)[0]
        tags = [TAGS[k] for k in EXTRACTOR(**enc).logits[0].argmax(-1).tolist()]
    conf, k = probs.max().item(), int(probs.argmax())
    dept = ROUTER.config.id2label[k] if conf >= REVIEW_BELOW else "REVIEW"
    ents = [{"type": kind, "text": clean[a:b]} for a, b, kind in spans_from_tags(tags, offsets)]
    return {"department": dept, "confidence": round(conf, 3), "entities": ents, "text": clean}
    # END SOLUTION


# %%
try:
    out = predict("Street light LP-1204 is out on Street 300 in District 5. Call me on +999 12 345 6789.")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    U.check("[PHONE]" in out["text"] and "+999" not in json.dumps(out), "the number never reaches the models or the reply")
    U.check(set(out) == {"department", "confidence", "entities", "text"}, "the reply has the four fields")
except NotImplementedError:
    def predict(text):  # reference version, so the rest of the lab runs
        clean = U.normalise(FILE.sub("[FILE]", PHONE.sub("[PHONE]", text)))
        enc = TOK(clean, truncation=True, max_length=64, return_offsets_mapping=True, return_tensors="pt")
        offsets = [tuple(o) for o in enc.pop("offset_mapping")[0].tolist()]
        with torch.no_grad():
            probs = ROUTER(**enc).logits.softmax(-1)[0]
            tags = [TAGS[k] for k in EXTRACTOR(**enc).logits[0].argmax(-1).tolist()]
        conf = probs.max().item()
        dept = ROUTER.config.id2label[int(probs.argmax())] if conf >= REVIEW_BELOW else "REVIEW"
        return {"department": dept, "confidence": round(conf, 3), "text": clean,
                "entities": [{"type": k, "text": clean[a:b]} for a, b, k in spans_from_tags(tags, offsets)]}
    print("✏️ predict() is not written yet: a reference version stands in")

# %% [markdown]
# ## 2 · Latency against the target (7')
#
# The intake desk's target: 95% of requests answered within `TARGET_MS` on one processor thread. The median says
# what a typical request waits; the 95th percentile what one request in twenty waits, or longer.
#
# ✏️ **Exercise** · Write `percentile(values, q)` by the nearest-rank rule: sort, and take the value at position
# `ceil(q / 100 · n)` counting from 1.

# %%
TARGET_MS = 50


def percentile(values: list[float], q: float) -> float:
    # BEGIN SOLUTION
    import math
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q / 100 * len(ordered))) - 1]
    # END SOLUTION


# %%
for r in TEST[:5]:
    predict(r["text"])  # warm up
TIMES = []
for r in TEST[: U.pick(300, 60)]:
    with U.Timer() as t:
        predict(r["text"])
    TIMES.append(t.ms)
try:
    U.check(percentile([5, 1, 4, 2, 3], 50) == 3 and percentile(list(range(1, 101)), 95) == 95, "percentile cases")
    LAT = {"p50_ms": U.r4(percentile(TIMES, 50)), "p95_ms": U.r4(percentile(TIMES, 95)), "n": len(TIMES)}
except NotImplementedError:
    LAT = {"p50_ms": U.r4(statistics.median(TIMES)), "p95_ms": None, "n": len(TIMES)}
    print("✏️ percentile() is not written yet: median only")
print(LAT, "| target p95 ≤", TARGET_MS, "ms:", "met" if LAT["p95_ms"] and LAT["p95_ms"] <= TARGET_MS else "not shown")
print("Machine dependent: measured on this machine, one thread, one request at a time.")

# %% [markdown]
# ## 3 · A small web service with a demo page (8')
#
# The standard library's `http.server` is enough for a demo: `GET /` returns the page, `POST /predict` takes
# `{"text": ...}` and returns the result of `predict` as JSON. The server listens on this computer only
# (`127.0.0.1`), on a free port, in a background thread, and is stopped at the end of task 4.
#
# ✏️ **Exercise** · Write `do_POST`: read `Content-Length` bytes, parse the JSON, reply 400 if `text` is missing or
# longer than 1,000 characters, otherwise 200 with `predict(text)` as JSON in UTF-8.

# %%
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Request intake demo</title>
<style>body{font-family:system-ui,sans-serif;max-width:40rem;margin:2rem auto;padding:0 1rem}
textarea{width:100%;min-height:6rem}pre{white-space:pre-wrap;background:#f4f4f4;padding:1rem}</style>
<h1>Request intake demo</h1><p>Synthetic requests only. A person reviews every routing marked REVIEW.</p>
<textarea id="t" dir="auto">Street light LP-1204 is out on Street 300 in District 5.</textarea>
<p><button id="go">Route and extract</button></p><pre id="out"></pre>
<script>document.getElementById('go').onclick=async()=>{const r=await fetch('/predict',{method:'POST',
headers:{'Content-Type':'application/json'},body:JSON.stringify({text:document.getElementById('t').value})});
document.getElementById('out').textContent=JSON.stringify(await r.json(),null,1)}</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def reply(self, code: int, body: bytes, kind: str):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        else:
            self.reply(404, b'{"error": "not found"}', "application/json")

    def do_POST(self):
        # BEGIN SOLUTION
        if self.path != "/predict":
            return self.reply(404, b'{"error": "not found"}', "application/json")
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except ValueError:
            data = {}
        text = data.get("text") if isinstance(data, dict) else None
        if not isinstance(text, str) or not text.strip() or len(text) > 1000:
            return self.reply(400, b'{"error": "send {\\"text\\": ...} of 1 to 1000 characters"}', "application/json")
        body = json.dumps(predict(text), ensure_ascii=False).encode("utf-8")
        self.reply(200, body, "application/json; charset=utf-8")
        # END SOLUTION

    def log_message(self, *args):  # keep the notebook quiet; a real service logs, without request text
        pass


SERVER = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=SERVER.serve_forever, daemon=True).start()
BASE_URL = f"http://127.0.0.1:{SERVER.server_address[1]}"
print("serving the demo on this computer only (port chosen by the system)")

# %% [markdown]
# ## 4 · Smoke test (5')
#
# A smoke test does not measure quality: it proves the service answers, in both languages, and refuses bad input.

# %%
def post(payload) -> tuple[int, dict]:
    req = urllib.request.Request(BASE_URL + "/predict", data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, {}


try:
    with urllib.request.urlopen(BASE_URL + "/", timeout=10) as resp:
        U.check(resp.status == 200 and b"<textarea" in resp.read(), "GET / returns the demo page")
    for sample in (TEST[0]["text"], next(r["text"] for r in TEST if r["lang"] == "ar")):
        code, body = post({"text": sample})
        U.check(code == 200 and body.get("department") in U.DEPTS + ["REVIEW"], f"POST /predict answers: {body.get('department')}")
    U.check(post({})[0] == 400 and post({"text": "x" * 1001})[0] == 400, "missing or oversized text is refused with 400")
except (NotImplementedError, ConnectionError):  # an unwritten do_POST() closes the connection without a reply
    print("✏️ do_POST() is not written yet: the server closed the connection without an answer")
finally:
    SERVER.shutdown()
    SERVER.server_close()
    print("server stopped")

# %% [markdown]
# ## 5 · The model card (9')
#
# A model card states what the models are for, how they were trained, how well they do by class and by language,
# where they fail, and who decides when they are unsure.
#
# ✏️ **Exercise** · Write `results()`: run `predict` on the whole test split and return the routing macro F1
# (requests marked `REVIEW` count as wrong), F1 per department, macro F1 per variety, and the share of requests sent
# to `REVIEW`.

# %%
def results() -> dict:
    # BEGIN SOLUTION
    outs = [predict(r["text"]) for r in TEST]
    y, yhat = [r["label"] for r in TEST], [o["department"] for o in outs]
    per = f1_score(y, yhat, labels=U.DEPTS, average=None, zero_division=0)
    res = {"macro_f1": U.r4(f1_score(y, yhat, labels=U.DEPTS, average="macro", zero_division=0)),
           "per_department": {d: U.r4(v) for d, v in zip(U.DEPTS, per)},
           "review_share": U.r4(sum(p == "REVIEW" for p in yhat) / len(yhat)), "by_variety": {}}
    for v in ("en", "msa", "gulf"):
        idx = [i for i, r in enumerate(TEST) if r["variety"] == v]
        present = [d for d in U.DEPTS if any(y[i] == d for i in idx)]  # a slice may lack a rare one
        res["by_variety"][v] = U.r4(f1_score([y[i] for i in idx], [yhat[i] for i in idx], labels=present,
                                             average="macro", zero_division=0))
    return res
    # END SOLUTION


# %%
try:
    RES = results()
except NotImplementedError:
    RES = None
    print("✏️ results() is not written yet: the card below has no results table")
CARD = ["# Model card: request intake router and extractor", "",
        "**Intended use.** Suggest a department and list the places and assets in a citizen request to the "
        "municipality's intake staff. A person confirms every routing; requests below "
        f"{REVIEW_BELOW} confidence go to a person directly. Not for decisions about citizens.", "",
        "**Models.** The course encoder (2 layers, hidden size 128) fine-tuned for routing (8 departments) and for "
        "entities (DIST, STREET, LANDMARK, ASSET, DATE) on 1,392 synthetic training requests.", "",
        "**Data handling.** Contact numbers and file codes are masked before the models see a request and are "
        "never returned or logged.", ""]
if RES:
    CARD += ["## Routing results on the test split", "", "| Department | F1 |", "|---|---|"]
    CARD += [f"| {d} | {v:.2f} |" for d, v in RES["per_department"].items()]
    CARD += ["", "| Variety | Macro F1 |", "|---|---|"] + [f"| {v} | {f:.2f} |" for v, f in RES["by_variety"].items()]
    CARD += ["", f"Macro F1 {RES['macro_f1']:.2f}; {100 * RES['review_share']:.0f}% of requests sent to a person.", ""]
CARD += [f"**Latency.** Median {LAT['p50_ms']:.0f} ms" + (f", 95th percentile {LAT['p95_ms']:.0f} ms" if LAT["p95_ms"] else "")
         + f" on one processor thread of the machine that ran this notebook (machine dependent); target {TARGET_MS} ms.", "",
         "**Known limits.** " + (f"Weakest variety on this test split: {min(RES['by_variety'], key=RES['by_variety'].get)}; "
                                 f"weakest department: {min(RES['per_department'], key=RES['per_department'].get)}. "
                                 if RES else "")
         + "The encoder saw no Gulf dialect in pretraining, and the training split holds no indirect phrasings. "
         "Synthetic data only: measure again on real requests before any use.", ""]
(U.artifacts("D3_4") / "MODEL_CARD.md").write_text("\n".join(CARD), encoding="utf-8", newline="\n")
U.save_json(U.artifacts("D3_4") / "service.json", {"latency": LAT, "results": RES})
print("\n".join(CARD))

# %% [markdown]
# ## ✱ Stretch · Batches
#
# Send the test requests through the models in batches of 1, 8 and 32 (padding to the longest), and plot requests
# per second against the time the last request of a batch waits. When would the intake desk batch?

# %% [markdown]
# ## Checkpoint
#
# 1. The median is 9 ms and the 95th percentile 40 ms. Which one do you compare with the target, and why?
#    <details><summary>Answer</summary>The 95th percentile: the target is about the slow requests, which the median hides.</details>
# 2. Why does the service listen on 127.0.0.1 in the lab?
#    <details><summary>Answer</summary>Only this computer can reach it: a demo is not a hardened public service.</details>
# 3. Why does a request below the confidence threshold go to a person rather than to the most likely department?
#    <details><summary>Answer</summary>A wrong routing delays a citizen's request; staff decide when the model is unsure.</details>
#
# **Carry forward.** `artifacts/D3_4/`: the start of your capstone (see `capstone/README.md`).
