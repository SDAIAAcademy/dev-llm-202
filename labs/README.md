# Applied Natural Language Processing Engineering: labs

Twelve notebooks, one for each session, on 2,000 synthetic requests to a municipality's request intake.
Every lab runs on a laptop processor or on Colab without a graphics card, without a key and without
downloading a model: the course ships its own small encoder in `data/encoder/`.

## Quick start

- **Google Colab.** Open a notebook from the table below; its first cell clones this repository and installs
  the two packages Colab lacks (`requirements-colab.txt`).
- **Your own computer.** Install [uv](https://docs.astral.sh/uv/), clone the repository, then in `labs/`, in
  Windows PowerShell, macOS or Linux:

  ```
  uv sync
  uv run jupyter lab
  ```

  Open `00_setup_check.ipynb` first. On Windows, if the repository sits in a deep folder, set
  `UV_PROJECT_ENVIRONMENT` to a short folder before `uv sync`.

| Unit | Session | Notebook |
|---|---|---|
| Setup | Check the environment before Day 1 | [`00_setup_check.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-llm-202/blob/main/labs/00_setup_check.ipynb) |
| Day 1 | 1.1 · Compare token counts of three tokenisers on parallel text (graded, AI off) | [`D1_1_tokenisers.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-llm-202/blob/main/labs/D1_1_tokenisers.ipynb) |
| Day 1 | 1.2 · Normalise Arabic requests and measure the change (added lab) | [`D1_2_normalise.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-llm-202/blob/main/labs/D1_2_normalise.ipynb) |
| Day 1 | 1.3 · Build and score semantic search over 2,000 requests (graded) | [`D1_3_semantic_search.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-llm-202/blob/main/labs/D1_3_semantic_search.ipynb) |
| Day 1 | 1.4 · Trace a sentence through the small encoder (added lab) | [`D1_4_attention_trace.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-llm-202/blob/main/labs/D1_4_attention_trace.ipynb) |
| Day 2 | 2.1 · Read a checkpoint and its model card (added lab) | [`D2_1_checkpoint.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-llm-202/blob/main/labs/D2_1_checkpoint.ipynb) |
| Day 2 | 2.2 · Baselines before any model (added lab) | [`D2_2_baselines.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-llm-202/blob/main/labs/D2_2_baselines.ipynb) |
| Day 2 | 2.3 · A prompted model as a zero-shot router (added lab) | [`D2_3_zero_shot.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-llm-202/blob/main/labs/D2_3_zero_shot.ipynb) |
| Day 2 | 2.4 · Route requests three ways and compare (graded) | [`D2_4_three_ways.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-llm-202/blob/main/labs/D2_4_three_ways.ipynb) |
| Day 3 | 3.1 · Train an entity extractor and inspect errors (graded) | [`D3_1_entities.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-llm-202/blob/main/labs/D3_1_entities.ipynb) |
| Day 3 | 3.2 · Adapt a model with low-rank adapters (graded) | [`D3_2_lora.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-llm-202/blob/main/labs/D3_2_lora.ipynb) |
| Day 3 | 3.3 · Fit training into a memory budget (added lab) | [`D3_3_qlora.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-llm-202/blob/main/labs/D3_3_qlora.ipynb) |
| Day 3 | 3.4 · Serve, time and document the service (added lab; capstone start) | [`D3_4_service.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/dev-llm-202/blob/main/labs/D3_4_service.ipynb) |

The five lab lines of the catalog entry are Labs 1.1, 1.3, 2.4, 3.1 and 3.2, with their wording kept. The
other seven are additions.

## How the labs work

- **Exercises.** A cell marked ✏️ raises `NotImplementedError` until you write it. Every exercise is followed
  by a check that prints a tick when your code is right, and by a safety net: if the exercise is not written yet,
  a reference value or the course's reference version stands in, so the rest of the notebook still runs.
- **Your variant.** Set `DLL_VARIANT` to the number the course team gives you before a graded lab. It changes the
  training seeds and the samples you inspect, so your lab note reports your own run. Variant 0 reproduces the
  slides.
- **Quick mode.** `DLL_QUICK=1` trains for fewer epochs and samples less: for trying things, not for lab notes.
- **Lab notes.** Copy `lab_note_template.md` for each graded lab (1.1, 1.3, 2.4, 3.1, 3.2).
- **Timings** printed by the labs are measured on the machine that runs them and change with it.
- **Artifacts.** Labs save what a later lab or your note reuses in `labs/artifacts/` (not committed).

In PowerShell, set a variable for the session before starting Jupyter:

```
$env:DLL_VARIANT = "7"
uv run jupyter lab
```

On macOS and Linux: `DLL_VARIANT=7 uv run jupyter lab`.

## The prompted model (Labs 2.3 and 2.4)

`llm.py` answers from the course's cached run of a free hosted model (`data/cache/prompted.jsonl`), so the
course prompt is answered at once. By default it makes **no network call**: a prompt the cache has not seen is
answered by a keyword stand-in, every result it gives is marked `standin`, and it must never be reported as a
model. To send your own prompts live, opt in with `DLL_LLM_PROVIDER=hosted` (copy `.env.example` to `.env`, or
set it before you start Jupyter; never commit `.env`). The endpoint is then a free one that answers without a
key (`https://text.pollinations.ai/openai`), a third-party service: when this course was built it allowed one
reply every 45 seconds per network address. Lab 2.3 sends at most eight requests live and switches to the
stand-in after five minutes. `.env` also takes any other OpenAI-compatible endpoint.

**Only synthetic, masked text is sent.** Lab 2.3 masks contact numbers and file codes before anything leaves.

## What is in `labs/`

| Path | What it holds |
|---|---|
| `_src/` | The percent-format sources of the notebooks (edit these) |
| `solutions/` | The notebooks with their solutions, public on purpose (see the course README on graded labs) |
| `data/requests.jsonl` | 2,000 requests with department labels, entity spans and a split by citizen file |
| `data/queries.jsonl`, `data/parallel.jsonl` | 50 search queries with their relevant requests; 50 parallel triples |
| `data/encoder/` | The course encoder, its tokeniser and its model card |
| `data/tokenizers/` | The English-only tokeniser of Lab 1.1 |
| `data/checkpoints/` | The supplied router and extractor that Labs 2.4, 3.1 and 3.4 fall back on |
| `data/reference/` | Reference results the safety nets load (variant 0) |
| `data/cache/` | The course's cached answers from the prompted model |
| `prepare_data.py` | Regenerates the data from its seed (standard library only) |
| `nlp_utils.py`, `llm.py` | The shared helpers and the prompted-model client |
| `_tools/` | `py2nb.py` builds the notebooks; `pretrain_encoder.py` trained the encoder; `make_reference.py` writes the reference results and checkpoints |
| `capstone/` | The capstone brief, next month's requests and a scorer |

The notebooks are generated from `_src/` by `uv run python _tools/py2nb.py` (from `labs/`), which also writes
`solutions/`. To run a notebook from the command line on Windows, set `$env:PYTHONUTF8 = "1"` first so the
Arabic in the cells is read correctly, then `uv run jupyter execute solutions/D1_1_tokenisers.ipynb`.
