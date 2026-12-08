<!-- academy:title -->
# Applied Natural Language Processing Engineering

هندسة معالجة اللغات الطبيعية التطبيقية

AI Engineering Track · SDAIA Academy · DEV-LLM-202 · Level 200

REPLACE: one line under the title: what participants can do after the course

The Academy's Applied NLP course. Participants trace Arabic and English text through tokenisers, embeddings and attention, build semantic search, and solve routing and entity-extraction tasks three ways: a classical baseline, a prompted generative model and a fine-tuned encoder. They adapt a model with low-rank adapters in free notebook memory and ship a small service with a model card. The data is a stream of synthetic citizen requests to a municipality.

**Format:** Intensive: 3 teaching days and a capstone day, with guided pre-work and a tracked follow-up task

**Course page:** https://sdaiaacademy.github.io/dev-llm-202/
<!-- /academy:title -->

## Outcomes

| | Outcomes | Level | Evidence |
|---|---|---|---|
| LO1 | Explain how tokenisation, embeddings and attention turn a sentence into a prediction, given an Arabic and an English sentence and a small encoder | Awareness | an annotated trace completed without AI assistance |
| LO2 | Implement semantic search and measure recall at ten for two embedding models, given 2,000 requests and 50 labelled queries | Applied | recall per model and per language |
| LO3 | Measure a classical baseline, a prompted generative model and a fine-tuned encoder against each other on a routing task, given a labelled set with eight departments | Applied | per-class F1, latency and cost in one table |
| LO4 | Implement a token-classification model that extracts named entities, given annotated bilingual requests | Applied | entity-level F1 on a held-out set and an error list |
| LO5 | Apply low-rank and quantised low-rank adapters to fit training into limited memory, given a small open-weight model on a free notebook accelerator | Applied | memory use and scores against full fine-tuning |
| LO6 | Build a routing and extraction service with a demo interface and a model card, given a CPU latency target | Performance | a running demo and results by class and language, defended live |

<!-- academy:units -->
## Units

| Unit | Title | Sessions | Slides |
|---|---|---|---|
| Day 1 | REPLACE: the theme of this unit, in a few words | REPLACE: the title of Session 1; REPLACE: the title of Session 2; REPLACE: the title of Session 3; REPLACE: the title of Session 4 | [`slides/day1.html`](slides/day1.html) |
| Day 2 | REPLACE: the theme of this unit, in a few words | REPLACE: the title of Session 1; REPLACE: the title of Session 2; REPLACE: the title of Session 3; REPLACE: the title of Session 4 | [`slides/day2.html`](slides/day2.html) |
| Day 3 | REPLACE: the theme of this unit, in a few words | REPLACE: the title of Session 1; REPLACE: the title of Session 2; REPLACE: the title of Session 3; REPLACE: the title of Session 4 | [`slides/day3.html`](slides/day3.html) |
| Capstone | Capstone project presentations |  | [`slides/capstone.html`](slides/capstone.html) |
<!-- /academy:units -->

## Case study

**REPLACE: the name of the fictional organisation every lab works on.** REPLACE: two sentences on the case study and its synthetic data

<!-- academy:labs -->
## Labs

Every lab is a notebook in `labs/`. Open it in Google Colab from the course page, or run it locally with `uv`. Exercises raise `NotImplementedError` until they are done; the reference versions are in `labs/solutions/`.

| | Session | Lab | File |
|---|---|---|---|
| 1.1 | Day 1 · Session 1 | REPLACE: what participants build in lab 1.1 | [`D1_1.ipynb`](labs/D1_1.ipynb) |
| 1.2 | Day 1 · Session 2 | REPLACE: what participants build in lab 1.2 | [`D1_2.ipynb`](labs/D1_2.ipynb) |
| 1.3 | Day 1 · Session 3 | REPLACE: what participants build in lab 1.3 | [`D1_3.ipynb`](labs/D1_3.ipynb) |
| 1.4 | Day 1 · Session 4 | REPLACE: what participants build in lab 1.4 | [`D1_4.ipynb`](labs/D1_4.ipynb) |
| 2.1 | Day 2 · Session 1 | REPLACE: what participants build in lab 2.1 | [`D2_1.ipynb`](labs/D2_1.ipynb) |
| 2.2 | Day 2 · Session 2 | REPLACE: what participants build in lab 2.2 | [`D2_2.ipynb`](labs/D2_2.ipynb) |
| 2.3 | Day 2 · Session 3 | REPLACE: what participants build in lab 2.3 | [`D2_3.ipynb`](labs/D2_3.ipynb) |
| 2.4 | Day 2 · Session 4 | REPLACE: what participants build in lab 2.4 | [`D2_4.ipynb`](labs/D2_4.ipynb) |
| 3.1 | Day 3 · Session 1 | REPLACE: what participants build in lab 3.1 | [`D3_1.ipynb`](labs/D3_1.ipynb) |
| 3.2 | Day 3 · Session 2 | REPLACE: what participants build in lab 3.2 | [`D3_2.ipynb`](labs/D3_2.ipynb) |
| 3.3 | Day 3 · Session 3 | REPLACE: what participants build in lab 3.3 | [`D3_3.ipynb`](labs/D3_3.ipynb) |
| 3.4 | Day 3 · Session 4 | REPLACE: what participants build in lab 3.4 | [`D3_4.ipynb`](labs/D3_4.ipynb) |
<!-- /academy:labs -->

## Capstone

A routing and extraction service for synthetic requests, submitted as a repository with a demo and a model card, with a ten-minute defence

**Submission:** REPLACE: what participants submit and how: a public repository link, or a shared folder for a course without code

## Prerequisites

- FND-AIC-101 How Machine Learning Works
- Trains a classifier in a notebook and reads precision, recall and F1

<!-- academy:tools -->
## Tools

Each line is a capability; the examples are interchangeable.

- **Model library and training framework:** Hugging Face Transformers, PyTorch
- **Embeddings and vector index:** Sentence Transformers, FAISS, LanceDB
- **Baselines and metrics:** scikit-learn, seqeval
- **Parameter-efficient fine-tuning:** PEFT, a hand-written low-rank adapter layer
- **Arabic text processing:** CAMeL Tools, Farasa
- **Demo interface:** Gradio, Streamlit
<!-- /academy:tools -->

<!-- academy:sources -->
## Sources

- REPLACE: every source the course cites, with its address, in course.json under "sources"; this list is written from there
<!-- /academy:sources -->

### National references

- Personal Data Protection Law (PDPL): REPLACE: the address of the official text
- SDAIA AI Ethics Principles: REPLACE: the address of the official text
