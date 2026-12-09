---
course: "Applied Natural Language Processing Engineering"
code: "DEV-LLM-202"
version: "2027.1.0"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/dev-llm-202/index.html"
---

# Applied Natural Language Processing Engineering

هندسة معالجة اللغات الطبيعية التطبيقية

AI Engineering Track · 3 teaching days + capstone day · 30 hours · Level 200

Trace Arabic and English requests through tokenisers, embeddings and attention, then route them and extract their entities three ways, adapt an encoder in limited memory and ship a measured service

The Academy's Applied NLP course. Participants trace Arabic and English text through tokenisers, embeddings and attention, build semantic search, and solve routing and entity-extraction tasks three ways: a classical baseline, a prompted generative model and a fine-tuned encoder. They adapt a model with low-rank adapters in free notebook memory and ship a small service with a model card. The data is a stream of synthetic citizen requests to a municipality.

**Who it is for:** Practitioners. Software engineers, data engineers and data scientists who put language, document and voice features into products and services.

**Format:** Intensive: 3 teaching days and a capstone day, with guided pre-work and a tracked follow-up task

## The case study

**The municipality's request intake (fictional, unnamed city).** A city municipality receives free-text requests from citizens in English, Modern Standard Arabic and Gulf dialect, and must route each to one of eight departments and pull out where and what: district, street, landmark, asset code and date. Participants work on 2,000 synthetic requests from 687 incidents, 50 search queries and 50 parallel triples, all generated with a fixed seed; places are numbered codes, requesters are file codes and no person or place has a name.

## The course

### Day 1: Representing text

Slides: https://sdaiaacademy.github.io/dev-llm-202/slides/day1.md

- **Session 1: Subword tokenisers**
  - Explain how byte-pair encoding builds a vocabulary from merges
  - Count tokens per word for English and Arabic by hand and in code
  - Price the same request in three tokenisers
  - [Lab 1.1: Compare token counts of three tokenisers on parallel text (35 min)](https://sdaiaacademy.github.io/dev-llm-202/labs/D1_1_tokenisers.ipynb)
- **Session 2: Arabic script, diacritics and normalisation**
  - Identify diacritics, tatweel, alef forms and Arabic-Indic digits in raw requests
  - Implement a normaliser step by step and test each step
  - Measure what normalising changes in vocabulary, tokens and duplicates
  - [Lab 1.2: Normalise Arabic requests and measure the change (35 min)](https://sdaiaacademy.github.io/dev-llm-202/labs/D1_2_normalise.ipynb)
- **Session 3: Embeddings, vector indexes and semantic search**
  - Embed requests with a count-based model and with the course encoder
  - Search a vector index for the nearest requests
  - Measure recall at ten per model and per language
  - [Lab 1.3: Build and score semantic search over 2,000 requests (35 min)](https://sdaiaacademy.github.io/dev-llm-202/labs/D1_3_semantic_search.ipynb)
- **Session 4: Attention and positions**
  - Compute one attention head by hand and check it against the model
  - Explain what position embeddings add to token embeddings
  - Follow a sentence from tokens to a predicted department
  - [Lab 1.4: Trace a sentence through the small encoder (35 min)](https://sdaiaacademy.github.io/dev-llm-202/labs/D1_4_attention_trace.ipynb)

### Day 2: Models that decide

Slides: https://sdaiaacademy.github.io/dev-llm-202/slides/day2.md

- **Session 1: Encoders, decoders and pretrained checkpoints**
  - Distinguish encoder, decoder and encoder-decoder models by their attention masks
  - Count a checkpoint's parameters and memory by number format
  - Read a model card for its data, limits and licence
  - [Lab 2.1: Read a checkpoint and its model card (35 min)](https://sdaiaacademy.github.io/dev-llm-202/labs/D2_1_checkpoint.ipynb)
- **Session 2: Baselines first, and the heads on top**
  - Build a majority, a keyword and a TF-IDF baseline for routing
  - Distinguish a sequence-classification head from a token-classification head
  - Report macro F1 per class and per language
  - [Lab 2.2: Baselines before any model (35 min)](https://sdaiaacademy.github.io/dev-llm-202/labs/D2_2_baselines.ipynb)
- **Session 3: A prompted model as a zero-shot classifier**
  - Write a routing prompt with department descriptions and a closed label set
  - Parse and validate a generative model's answer into one label
  - Compute precision, recall and F1 per class, and macro against micro
  - [Lab 2.3: A prompted model as a zero-shot router (35 min)](https://sdaiaacademy.github.io/dev-llm-202/labs/D2_3_zero_shot.ipynb)
- **Session 4: Labels, splits and leakage; fine-tuning an encoder**
  - Detect leakage from resubmitted requests across a random split
  - Fine-tune the course encoder for routing on a split by citizen file
  - Compare three routers on per-class F1, latency and cost in one table
  - [Lab 2.4: Route requests three ways and compare (35 min)](https://sdaiaacademy.github.io/dev-llm-202/labs/D2_4_three_ways.ipynb)

### Day 3: Adapting and shipping

Slides: https://sdaiaacademy.github.io/dev-llm-202/slides/day3.md

- **Session 1: Token classification for entities**
  - Mask personal identifiers before any training
  - Align word-level entity labels to subword tokens
  - Score extraction at entity level and list its errors
  - [Lab 3.1: Train an entity extractor and inspect errors (35 min)](https://sdaiaacademy.github.io/dev-llm-202/labs/D3_1_entities.ipynb)
- **Session 2: Low-rank adapters**
  - Implement a low-rank adapter around a frozen linear layer
  - Count trainable parameters and training memory
  - Compare an adapter run with full fine-tuning on the same split
  - [Lab 3.2: Adapt a model with low-rank adapters (35 min)](https://sdaiaacademy.github.io/dev-llm-202/labs/D3_2_lora.ipynb)
- **Session 3: Quantised low-rank adapters**
  - Quantise weights to four bits by blocks and measure the error
  - Train an adapter on a quantised frozen base
  - Choose the configuration that fits a memory budget
  - [Lab 3.3: Fit training into a memory budget (35 min)](https://sdaiaacademy.github.io/dev-llm-202/labs/D3_3_qlora.ipynb)
- **Session 4: CPU latency and a demo**
  - Measure median and 95th percentile latency on a processor
  - Serve routing and extraction behind a small web service with a demo page
  - Write a model card with results by class and language
  - [Lab 3.4: Serve, time and document the service (35 min)](https://sdaiaacademy.github.io/dev-llm-202/labs/D3_4_service.ipynb)

### Capstone: Capstone: a routing and extraction service and its defence

Slides: https://sdaiaacademy.github.io/dev-llm-202/slides/capstone.md

## Capstone

A routing and extraction service for synthetic requests, submitted as a repository with a demo and a model card, with a ten-minute defence

**What you submit:** Individual. A public GitHub repository link: a routing and extraction service for the municipality's next month of synthetic requests (labs/capstone/), with a demo, a model card that reports results by class and language and states where the service is weaker, the three-way routing comparison, training logs and the commit history kept. Then a ten-minute defence: six minutes of talk, then four of questions in which the participant scores the service on a held-out slice the assessor chooses and explains three of its errors.

**Rubric:**

- Three-way routing comparison on a leak-free split: per-class F1 by language, latency and cost in one table: 25%
- Entity extraction: entity-level F1 by type and language, with an error list: 20%
- Adaptation: a low-rank or quantised adapter run with memory use and scores against full fine-tuning: 15%
- Service and demo: meets the processor latency target, passes the smoke test, the demo runs: 20%
- Model card and responsible use: results by class and language, the weaker variety stated, identifiers masked before training: 20%

## Outcomes

- **LO1** Explain how tokenisation, embeddings and attention turn a sentence into a prediction, given an Arabic and an English sentence and a small encoder (Awareness) Evidence: an annotated trace completed without AI assistance
- **LO2** Implement semantic search and measure recall at ten for two embedding models, given 2,000 requests and 50 labelled queries (Applied) Evidence: recall per model and per language
- **LO3** Measure a classical baseline, a prompted generative model and a fine-tuned encoder against each other on a routing task, given a labelled set with eight departments (Applied) Evidence: per-class F1, latency and cost in one table
- **LO4** Implement a token-classification model that extracts named entities, given annotated bilingual requests (Applied) Evidence: entity-level F1 on a held-out set and an error list
- **LO5** Apply low-rank and quantised low-rank adapters to fit training into limited memory, given a small open-weight model on a free notebook accelerator (Applied) Evidence: memory use and scores against full fine-tuning
- **LO6** Build a routing and extraction service with a demo interface and a model card, given a CPU latency target (Performance) Evidence: a running demo and results by class and language, defended live

## Tools

- **Model library and training framework:** Hugging Face Transformers, PyTorch
- **Embeddings and vector index:** Sentence Transformers, FAISS, LanceDB
- **Baselines and metrics:** scikit-learn, seqeval
- **Parameter-efficient fine-tuning:** PEFT, a hand-written low-rank adapter layer
- **Arabic text processing:** CAMeL Tools, Farasa
- **Demo interface:** Gradio, Streamlit

## Prerequisites

- FND-AIC-101 How Machine Learning Works
- Trains a classifier in a notebook and reads precision, recall and F1
- Setup: a laptop processor with uv, or Google Colab. Nothing downloads a model: the course ships its own small encoder. Run 00_setup_check before Day 1; see labs/README.md.

## Sources

### Methods

- [Sennrich, Haddow and Birch (2016): Neural Machine Translation of Rare Words with Subword Units (byte-pair encoding)](https://aclanthology.org/P16-1162/)
- [Vaswani et al. (2017): Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Devlin et al. (2019): BERT, pre-training of deep bidirectional transformers](https://aclanthology.org/N19-1423/)
- [Hu et al. (2021): LoRA, low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685)
- [Dettmers et al. (2023): QLoRA, efficient finetuning of quantized language models](https://arxiv.org/abs/2305.14314)
- [Mitchell et al. (2019): Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993)

### Libraries

- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/index)
- [Hugging Face Tokenizers documentation](https://huggingface.co/docs/tokenizers/index)
- [PEFT documentation](https://huggingface.co/docs/peft/index)
- [bitsandbytes documentation](https://huggingface.co/docs/bitsandbytes/index)
- [FAISS documentation](https://faiss.ai/)
- [scikit-learn: metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [seqeval, entity-level evaluation for sequence labelling](https://github.com/chakki-works/seqeval)

### National references

- [Personal Data Protection Law (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/PersonalDataProtectionLaw.pdf)
- [AI Ethics Principles (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf)
- [Data Classification Policy (National Data Management Office, SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/DataClassificationPolicy.pdf)
- [Generative AI Guidelines for Government (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Files/GenAIGuidelinesForGovernmentENCompressed.pdf)

---

SDAIA Academy · AI Engineering Track · Applied Natural Language Processing Engineering

Course version 2027.1.0 · engine 1.0.0 · built 2026-12-09 · commit d63ae93
