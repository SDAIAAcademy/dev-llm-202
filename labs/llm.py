"""A small client for a prompted generative model behind an OpenAI-compatible chat endpoint,
with a cache and a scripted stand-in. Standard library only.

Settings (environment variables, or labs/.env; see .env.example):
    DLL_LLM_BASE_URL   the endpoint's base address (default: a free endpoint that needs no key)
    DLL_LLM_MODEL      the model name to ask for (default: openai)
    DLL_LLM_API_KEY    a key, when your endpoint needs one (empty by default)
    DLL_LLM_PROVIDER   'standin' (default): the cached answers, and the keyword stand-in for anything
                       not cached, with no network call; 'hosted' to opt in to live calls, so that a
                       cache miss goes to the endpoint; 'cache' to answer from the cache only (a miss
                       comes back with source='missing')
    DLL_LLM_MIN_INTERVAL  seconds to wait between two network calls (default 0); the free endpoint
                       allowed one reply every 45 seconds per network address in December 2026

Nothing is sent unless DLL_LLM_PROVIDER=hosted is set. Only synthetic, masked text from this course
is ever sent. Answers are cached in data/cache/prompted.jsonl, keyed by a digest of the model and the
messages, so a rerun with the same prompt is answered from the file: the course's own run is committed
there.

The stand-in is NOT a model: it matches keywords to departments. Every result it produces is
marked source='standin' and must be reported as such, never as a measured model result.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

LABS = Path(__file__).resolve().parent
CACHE = LABS / "data" / "cache" / "prompted.jsonl"
DEFAULT_BASE = "https://text.pollinations.ai/openai"


def _load_env() -> None:
    env = LABS / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


_load_env()


def settings() -> dict:
    return {"base": os.environ.get("DLL_LLM_BASE_URL", DEFAULT_BASE).rstrip("/"),
            "model": os.environ.get("DLL_LLM_MODEL", "openai"),
            "key": os.environ.get("DLL_LLM_API_KEY", ""),
            "provider": os.environ.get("DLL_LLM_PROVIDER", "standin"),
            "min_interval": float(os.environ.get("DLL_LLM_MIN_INTERVAL", "0") or 0)}


_LAST_CALL = [0.0]


def _digest(model: str, messages: list[dict]) -> str:
    """A short decimal key (K plus 11 digits): no letters that could spell a word."""
    raw = json.dumps({"model": model, "messages": messages}, ensure_ascii=False, sort_keys=True)
    return "K" + str(int(hashlib.sha256(raw.encode("utf-8")).hexdigest(), 16) % 10**11).zfill(11)


def _read_cache() -> dict:
    if not CACHE.exists():
        return {}
    out = {}
    with open(CACHE, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                out[row["key"]] = row
    return out


_CACHE = None


def _cache() -> dict:
    global _CACHE
    if _CACHE is None:
        _CACHE = _read_cache()
    return _CACHE


def _write_cache(row: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    _cache()[row["key"]] = row


# Keyword stand-in: the words that point at each department, in English and Arabic.
STANDIN_RULES = [
    ("FOOD", ["restaurant", "expired", "cockroach", "bakery", "مطعم", "المطعم", "منتهي", "صراصير", "المخبز", "البقالة"]),
    ("BUILD", ["construction", "permit", "wall", "debris", "بناء", "رخصة", "ترخيص", "جدار"]),
    ("SIGNS", ["signal", "stop sign", "crossing", "إشارة", "الإشارة", "اشارة", "الاشارة", "قف", "المشاة"]),
    ("LIGHT", ["light", "lamp", "الإنارة", "الانارة", "مصباح", "لمبة", "اللمبات", "الأنوار", "الانوار"]),
    ("DRAIN", ["drain", "flood", "manhole", "rain", "تصريف", "الأمطار", "الامطار", "المطر", "البالوعة", "المنهول", "التفتيش"]),
    ("PARKS", ["tree", "sprinkler", "swing", "playground", "شجرة", "رشاشات", "ملعب", "المرجيحة"]),
    ("WASTE", ["waste", "rubbish", "bin", "dumped", "smell", "النفايات", "الحاوية", "الحاويات", "الزبالة", "أثاث", "اثاث", "عفش", "رائحة", "ريحة"]),
    ("ROADS", ["pothole", "asphalt", "road", "pavement", "حفرة", "الأسفلت", "الاسفلت", "الزفلت", "الرصيف"]),
]


def _standin_reply(messages: list[dict]) -> str:
    text = messages[-1]["content"].lower()
    if "<request>" in text:
        text = text.split("<request>", 1)[1]
    for dept, words in STANDIN_RULES:
        if any(w in text for w in words):
            return dept
    return "UNKNOWN"


def chat(messages: list[dict], max_tokens: int = 8, temperature: float = 0.0, retries: int = 6,
         provider: str | None = None) -> dict:
    """Send one chat request. Returns {text, source, model, prompt_tokens, completion_tokens, ms}.
    source is 'cache', 'hosted' or 'standin'. ms is the wall time of this call on this machine
    and network (a cache hit reports the time of the original call as cached_ms)."""
    s = settings()
    provider = provider or s["provider"]
    key = _digest(s["model"], messages)
    hit = _cache().get(key)
    if hit:
        return {**hit, "source": "cache", "ms": 0.0}
    if provider == "cache":
        return {"key": key, "text": "", "source": "missing", "model": "", "prompt_tokens": None,
                "completion_tokens": None, "ms": 0.0}
    if provider != "standin":
        body = json.dumps({"model": s["model"], "messages": messages, "max_tokens": max_tokens,
                           "temperature": temperature}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if s["key"]:
            headers["Authorization"] = f"Bearer {s['key']}"
        for attempt in range(retries):
            wait = s["min_interval"] - (time.monotonic() - _LAST_CALL[0])
            if wait > 0:
                time.sleep(wait)
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(s["base"] + ("" if s["base"].endswith("/openai") else "/chat/completions"),
                                             data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                ms = (time.perf_counter() - t0) * 1000.0
                usage = data.get("usage") or {}
                row = {"key": key, "text": (data["choices"][0]["message"].get("content") or "").strip(),
                       "model": data.get("model", s["model"]), "prompt_tokens": usage.get("prompt_tokens"),
                       "completion_tokens": usage.get("completion_tokens"), "cached_ms": round(ms, 1)}
                _write_cache(row)
                _LAST_CALL[0] = time.monotonic()  # the interval runs from the last answer
                return {**row, "source": "hosted", "ms": round(ms, 1)}
            except urllib.error.HTTPError as err:
                last = err
                # a free endpoint queues anonymous callers: it answers 402 or 429 with Retry-After
                wait = err.headers.get("Retry-After") if err.headers else None
                time.sleep(float(wait) + 1 if wait and wait.replace(".", "", 1).isdigit() else 3 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as err:
                last = err
                time.sleep(3 * (attempt + 1))
        print(f"hosted endpoint unavailable ({type(last).__name__}); the stand-in answers instead")
    return {"key": key, "text": _standin_reply(messages), "source": "standin", "model": "standin (keyword rules, not a model)",
            "prompt_tokens": None, "completion_tokens": None, "ms": 0.0}
