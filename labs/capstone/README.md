# Capstone: a routing and extraction service and its defence

**The brief.** The municipality's request intake wants a service for next month's requests: it routes each
request to one of the eight departments, extracts the district, street, landmark, asset code and date, answers
fast enough on an ordinary processor, has a demo page staff can try, and comes with a model card that says
honestly where it works and where it does not.

Individual work. AI-full: you may use any assistant for any part, and you defend every line live.

## What you start from

| File | What it is |
|---|---|
| `data/next_month.jsonl` | 600 synthetic requests of the next month (more Gulf dialect than the training month), with labels and entity spans; regenerate with `uv run python capstone/prepare_capstone.py` |
| `../data/requests.jsonl` | The 2,000 requests of the labs, with the split by citizen file |
| `../data/checkpoints/` | The course's supplied router and extractor |
| `supplied_predictions.py` | Runs the supplied models over a file and writes predictions |
| `score.py` | Scores predictions against a labelled file: routing and entity F1 by department, type and variety |
| Lab 3.4 | A predict function, latency, a small service with a demo page, a smoke test and a model card |

From `labs/`:

```
uv run python capstone/supplied_predictions.py capstone/data/next_month.jsonl supplied.jsonl
uv run python capstone/score.py supplied.jsonl capstone/data/next_month.jsonl
```

## What you submit

A link to a **public GitHub repository**, yours alone, holding:

1. **The three-way routing comparison** on a split by citizen file: a classical baseline, a prompted model and
   a fine-tuned encoder, with per-class F1 by language, latency and cost in one table (from Lab 2.4, extended
   to next month's requests).
2. **Entity extraction**: entity-level F1 by type and language, with an error list (from Lab 3.1).
3. **Adaptation**: a low-rank or quantised adapter run, with memory use and scores against full fine-tuning
   (from Labs 3.2 and 3.3).
4. **The service and its demo**: one predict function, the latency against the processor target (95th
   percentile under 50 ms on one thread, or the target the course team sets), a smoke test that passes, a demo
   page that runs, and the command to start it.
5. **A model card**: results by class and language, the weaker variety stated, identifiers masked before
   training, intended use, and who decides when the service is unsure.
6. **Training logs and the commit history, kept.** Do not squash or rewrite history: it is part of the
   evidence that the work is yours.

Never commit a key, a `.env` file or real personal data. Only synthetic, masked text may go to a hosted model.

**The prompted model needs live calls.** `labs/llm.py` makes no network call by default: a prompt it has not
cached is answered by the keyword stand-in, which must never be reported as a model. Set
`DLL_LLM_PROVIDER=hosted` (in `labs/.env`) to send your masked requests to the endpoint. The free endpoint answered
one request every 45 seconds per network address when the course was built, so all 600 requests would take hours:
score the prompted model on a subset with every department present, as Lab 2.4 does, and say how many requests it
covers.

## The defence: ten minutes

- **Six minutes of talk**: the table that decided your router, the extractor's weakest type, what the
  adapter saved, the latency you measured, and the model card's limits.
- **Four minutes of questions.** The assessor hands you a held-out slice of requests you have not seen. You run
  your service on it, the assessor scores it, and you explain three of its errors.

## Rubric

| Criterion | Weight |
|---|---|
| Three-way routing comparison on a leak-free split: per-class F1 by language, latency and cost in one table | 25 |
| Entity extraction: entity-level F1 by type and language, with an error list | 20 |
| Adaptation: a low-rank or quantised adapter run with memory use and scores against full fine-tuning | 15 |
| Service and demo: meets the processor latency target, passes the smoke test, the demo runs | 20 |
| Model card and responsible use: results by class and language, the weaker variety stated, identifiers masked before training | 20 |

The capstone is 40% of the course and the live defence a further 10%. To pass the course you need 60% on the
capstone (see the course README for the full rule).
