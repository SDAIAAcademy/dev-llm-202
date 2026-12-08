# %% [markdown]
# # Setup check
#
# Run this before Day 1, on Colab or on your own computer. It takes about a minute and changes nothing.
# Every line that starts with a tick passed; a stop with "check failed" says what to fix.
#
# **On your own computer**, from the repository's `labs/` folder, in Windows PowerShell, macOS or Linux:
#
# ```
# uv sync
# uv run jupyter lab
# ```
#
# Then open `00_setup_check.ipynb`. No model is downloaded: the course encoder and its tokenisers are in
# `labs/data/` (about 2 MB).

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

# %%
import importlib
import nlp_utils as U

U.check(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]} (3.11 or newer)")
for name in ("numpy", "sklearn", "torch", "transformers", "tokenizers", "seqeval", "faiss"):
    mod = importlib.import_module(name)
    U.check(True, f"{name} {getattr(mod, '__version__', 'installed')}")

# %%
rows = U.load_requests()
U.check(len(rows) == 2000, "2,000 synthetic requests in data/requests.jsonl")
U.check({r["split"] for r in rows} == {"train", "dev", "test"}, "train, dev and test splits present")
U.check((U.ENCODER_DIR / "model.safetensors").exists(), "the course encoder is in data/encoder/")

# %%
with U.Timer() as t:
    vecs = U.encode(["Street light is out in District 5.", "عمود الإنارة لا يعمل في حي 5."])
U.check(vecs.shape == (2, 128), "the encoder turns two requests into two vectors of 128 numbers")
print(f"English and Arabic rendering of one request: similarity {float(vecs[0] @ vecs[1]):.2f} "
      f"({t.ms:.0f} ms on this machine, machine dependent)")

# %%
import llm

s = llm.settings()
print("prompted model endpoint:", s["base"], "| provider:", s["provider"], "| key set:", bool(s["key"]))
U.check(llm.CACHE.exists(), "the course's cached answers are in data/cache/prompted.jsonl")
print("Lab 2.3 calls this endpoint only with synthetic, masked text. If it cannot be reached, a keyword stand-in "
      "answers and every result says so.")
print("Mode:", "quick (DLL_QUICK=1)" if U.QUICK else "full", "| variant:", U.VARIANT)
