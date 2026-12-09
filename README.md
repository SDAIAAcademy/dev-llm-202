<!-- academy:title -->
# Applied Natural Language Processing Engineering

هندسة معالجة اللغات الطبيعية التطبيقية

AI Engineering Track · SDAIA Academy · DEV-LLM-202 · Level 200

Trace Arabic and English requests through tokenisers, embeddings and attention, then route them and extract their entities three ways, adapt an encoder in limited memory and ship a measured service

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
| Day 1 | Representing text | Subword tokenisers; Arabic script, diacritics and normalisation; Embeddings, vector indexes and semantic search; Attention and positions | [`slides/day1.html`](slides/day1.html) |
| Day 2 | Models that decide | Encoders, decoders and pretrained checkpoints; Baselines first, and the heads on top; A prompted model as a zero-shot classifier; Labels, splits and leakage; fine-tuning an encoder | [`slides/day2.html`](slides/day2.html) |
| Day 3 | Adapting and shipping | Token classification for entities; Low-rank adapters; Quantised low-rank adapters; CPU latency and a demo | [`slides/day3.html`](slides/day3.html) |
| Capstone | Capstone: a routing and extraction service and its defence |  | [`slides/capstone.html`](slides/capstone.html) |
<!-- /academy:units -->

## Case study

**The municipality's request intake (fictional, unnamed city).** A city municipality receives free-text requests from citizens in English, Modern Standard Arabic and Gulf dialect, and must route each one to one of eight departments (roads, street lighting, waste, parks, drainage, building control, food safety, traffic signs) and pull out the district, street, landmark, asset code and date.

The data is synthetic and generated with a fixed seed by `labs/prepare_data.py`: 2,000 requests from 687 incidents, split by citizen file into 1,392 training, 198 development and 410 test requests; 50 labelled search queries; 50 parallel triples for tokeniser costs. Places are numbered codes (`Street 215`, `District 4`), requesters are file codes, and no person or place has a name. Contact numbers use a prefix no country has. Planted problems for the labs to find: resubmitted requests, some mislabelled training rows, two rare departments, Arabic spelling noise, decoy numbers, and indirect requests that describe an effect rather than the problem (only in the development and test splits).

<!-- academy:labs -->
## Labs

Every lab is a notebook in `labs/`. Open it in Google Colab from the course page, or run it locally with `uv`. Exercises raise `NotImplementedError` until they are done; the reference versions are in `labs/solutions/`.

| | Session | Lab | File |
|---|---|---|---|
| 1.1 | Day 1 · Session 1 | Compare token counts of three tokenisers on parallel text | [`D1_1_tokenisers.ipynb`](labs/D1_1_tokenisers.ipynb) |
| 1.2 | Day 1 · Session 2 | Normalise Arabic requests and measure the change | [`D1_2_normalise.ipynb`](labs/D1_2_normalise.ipynb) |
| 1.3 | Day 1 · Session 3 | Build and score semantic search over 2,000 requests | [`D1_3_semantic_search.ipynb`](labs/D1_3_semantic_search.ipynb) |
| 1.4 | Day 1 · Session 4 | Trace a sentence through the small encoder | [`D1_4_attention_trace.ipynb`](labs/D1_4_attention_trace.ipynb) |
| 2.1 | Day 2 · Session 1 | Read a checkpoint and its model card | [`D2_1_checkpoint.ipynb`](labs/D2_1_checkpoint.ipynb) |
| 2.2 | Day 2 · Session 2 | Baselines before any model | [`D2_2_baselines.ipynb`](labs/D2_2_baselines.ipynb) |
| 2.3 | Day 2 · Session 3 | A prompted model as a zero-shot router | [`D2_3_zero_shot.ipynb`](labs/D2_3_zero_shot.ipynb) |
| 2.4 | Day 2 · Session 4 | Route requests three ways and compare | [`D2_4_three_ways.ipynb`](labs/D2_4_three_ways.ipynb) |
| 3.1 | Day 3 · Session 1 | Train an entity extractor and inspect errors | [`D3_1_entities.ipynb`](labs/D3_1_entities.ipynb) |
| 3.2 | Day 3 · Session 2 | Adapt a model with low-rank adapters | [`D3_2_lora.ipynb`](labs/D3_2_lora.ipynb) |
| 3.3 | Day 3 · Session 3 | Fit training into a memory budget | [`D3_3_qlora.ipynb`](labs/D3_3_qlora.ipynb) |
| 3.4 | Day 3 · Session 4 | Serve, time and document the service | [`D3_4_service.ipynb`](labs/D3_4_service.ipynb) |
<!-- /academy:labs -->

## Capstone

A routing and extraction service for synthetic requests, submitted as a repository with a demo and a model card, with a ten-minute defence

**Submission:** Individual. A public GitHub repository link: a routing and extraction service for the municipality's next month of synthetic requests (`labs/capstone/`), with a demo, a model card that reports results by class and language and states where the service is weaker, the three-way routing comparison, training logs and the commit history kept. Then a ten-minute defence: six minutes of talk, then four of questions in which the participant scores the service on a held-out slice the assessor chooses and explains three of its errors.

The brief, the data generator, the supplied predictions and the scorer are in [`labs/capstone/`](labs/capstone/README.md).

### Capstone rubric

The entry gives no weights; these are the course's own.

| Criterion | Weight |
|---|---|
| Three-way routing comparison on a leak-free split: per-class F1 by language, latency and cost in one table | 25 |
| Entity extraction: entity-level F1 by type and language, with an error list | 20 |
| Adaptation: a low-rank or quantised adapter run with memory use and scores against full fine-tuning | 15 |
| Service and demo: meets the processor latency target, passes the smoke test, the demo runs | 20 |
| Model card and responsible use: results by class and language, the weaker variety stated, identifiers masked before training | 20 |

The processor latency target is a 95th percentile under 50 ms per request on one thread, or the target the course team sets.

## Prerequisites

- FND-AIC-101 How Machine Learning Works
- Trains a classifier in a notebook and reads precision, recall and F1

## Hours

30 hours in all, as the entry sets them: instruction 5, lab 7, guided self-study 8, assessment 2, capstone 8. In minutes:

| Block | Minutes | Made of |
|---|---|---|
| Instruction | 300 | 12 sessions × 25 minutes of teaching |
| Labs | 420 | 12 labs × 35 minutes |
| Guided self-study | 480 | pre-work 120 (Python and scikit-learn refresher, `00_setup_check`); after Day 1, 60; after Day 2, 60; capstone plan 60; tracked follow-up task 180 |
| Assessment | 120 | supervised check without AI, two parts of 60 minutes |
| Capstone | 480 | tracked build 180; capstone day 300 (opening 15, preparation 45, 16 defences of 10 minutes with 2-minute changeovers 192, review 28, follow-up brief 20) |
| **Total** | **1,800** | **30 hours** |

## Assessment

As the catalog entry sets it:

- Supervised check without AI assistance: trace tokens and compute F1 by hand (15%)
- Graded labs (35%)
- Capstone (40%)
- Live defence (10%)

**Passing:** 70% overall, 60% on the capstone and a pass on the supervised check

**Authenticity:** Training logs and commit history; in the defence the participant scores the service on a held-out slice the assessor chooses and explains three of its errors

**Certificate:** completion with assessed work

The graded labs are the entry's five lab lines, Labs 1.1, 1.3, 2.4, 3.1 and 3.2, at 7% each (the course's own split). Each is marked from a lab note (`labs/lab_note_template.md`) written from the participant's own run with their `DLL_VARIANT`, which changes the training seeds and the samples inspected. The other seven labs are additions and are not graded. `assessments/bank.json` holds 25 practice questions, four or five for each outcome; they are not part of the grade.

**Public solutions.** The solution notebooks are public on purpose. A lab note is marked on the participant's own run with their variant, which the trainer reruns to compare, and above all on the participant's own reading of the figures. The variant changes the training seeds (Labs 2.4, 3.1 and 3.2) or the words traced and the misses read (Labs 1.1 and 1.3), so a note copied from another participant's run does not match the rerun. Authenticity for the course as a whole rests on the supervised check, the capstone's training logs and commit history, and the defence on a held-out slice, which together carry 65% of the grade.

## AI policy

As the catalog entry sets it: AI-off for the first tokenisation lab and the supervised check. AI-tutor in the other labs. AI-full in the capstone, which the participant defends live.

The first tokenisation lab is Lab 1.1, *Compare token counts of three tokenisers on parallel text*, AI off for the whole lab. In AI-tutor labs an assistant may explain an error or an idea; it does not write the solution. Only synthetic, masked text goes to a hosted model, and nothing classified Restricted or higher goes into a generative AI tool.

## Responsible use

As the catalog entry sets it: Covers personal data in free text and honest reporting by language. Participants mask identifiers before training and state in the model card where the model is weaker for one language or dialect.

Lab 2.3 masks contact numbers and file codes before any request leaves the machine; Lab 3.1 masks them before training and proves none remain; Lab 3.4 writes a model card from measured figures, with results by department and variety, the weaker variety named, and requests below a confidence threshold sent to a person. Segregation of duties in the capstone: the service suggests and intake staff confirm the routing; the person who signs off the model card is not the person who trained the model.

## What is not written, and what did not run

- **Not written: the supervised check paper and its key** (two parts of 60 minutes, AI off: trace tokens through a merge list, compute precision, recall and F1 by hand). The practice bank is not the paper.
- **Not written: an Arabic edition.** The course is in English; requests in the data are in English, Modern Standard Arabic and Gulf dialect.
- **Ran end to end:** all thirteen notebooks (setup check and twelve labs), solution and participant versions, in full mode, on one Windows AMD64 laptop with 14 logical processors, Python 3.14, PyTorch 2.15 on the processor and Transformers 5.27; and a fresh clone that built, checked and ran the solutions. Not run on Colab, macOS or Linux.
- **The prompted model is a free third-party endpoint** (`https://text.pollinations.ai/openai`) that answers without a key and, when the course was built, allowed one reply every 45 seconds per network address. The course's run answered 150 of the 410 test requests (departments taken in turn, at least 12 of each) over several hours; Labs 2.3 and 2.4 score the prompted model on those 150 and say so. By default the labs make no network call: they replay the cached answers, and a prompt the cache has not seen is answered by a keyword stand-in that is labelled `standin` and never reported as a model. Live calls are opt-in (`DLL_LLM_PROVIDER=hosted`), and a classroom shares one address. The endpoint may change or disappear; `labs/llm.py` takes any OpenAI-compatible endpoint from `.env`.
- **No open-weight model is downloaded.** Outcome LO5 names a small open-weight model on a free notebook accelerator; the labs use the course's own encoder (`labs/data/encoder/`, about 1.6 MB, trained for the course) on a processor, and write the low-rank and quantised adapters by hand. Day 3 shows the PEFT and bitsandbytes recipe for an accelerator, and the follow-up task offers it, but the course did not run it.
- **Latency and training times** in the labs and on the slides are machine dependent; every other figure is reproducible from the seed and the cached hosted answers (`labs/_tools/figures.py` prints each one).
- **The course encoder loses to the character baseline** on macro F1 (0.708 against 0.852 on the 150 requests of Lab 2.4), mostly on indirect requests, which the training split does not hold, while the hosted model scored 1.00 on the same 150. The slides report both as measured, with the caveat that the requests are synthetic and templated.

## Trainer pack

The held-out defence slices and their keys, the private seed that generates them, and the marking guide (graded-lab marking by rerunning the participant's variant, capstone descriptors, the defence protocol and its moderation) are kept outside this repository, in the trainer pack, so that they stay private. Ask the course owner for it.

## This course's own choices

Where the entry is silent, the course decides; these are its own rules, not the entry's:

- Seven labs are additions to the entry's five lab lines and say so in their summaries: 1.2, 1.4, 2.1, 2.2, 2.3, 3.3 and 3.4.
- Graded labs at 7% each; capstone rubric weights 25, 20, 15, 20, 20; the defence split as six minutes of talk and four of questions.
- The prompted router is scored on the test requests the hosted run answered, and says how many.
- Below a router confidence of 0.6 the service answers REVIEW and a person decides; the scorer counts REVIEW as wrong.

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
<!-- /academy:sources -->

### National references: the passages cited

The course cites only the passages below, read in the official English texts.

- **Personal Data Protection Law (PDPL)**, https://sdaia.gov.sa/en/SDAIA/about/Documents/PersonalDataProtectionLaw.pdf. Article 11 limits the personal data collected to the minimum necessary for its purpose. Used in Lab 2.3 (masking before a hosted model) and Lab 3.1 (masking before training).
- **SDAIA AI Ethics Principles**, https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf. Fairness, Privacy and Security, Transparency and Explainability, and Accountability and Responsibility, used for results by variety, masking, the model card and its sign-off (Day 3, Session 4).
- **Data Classification Policy** (National Data Management Office), https://sdaia.gov.sa/en/SDAIA/about/Documents/DataClassificationPolicy.pdf: four levels, Top Secret, Secret, Restricted and Public. The course's data rule uses them: nothing classified Restricted or higher goes into a generative AI tool.
- **Generative AI Guidelines for Government**, https://sdaia.gov.sa/en/SDAIA/about/Files/GenAIGuidelinesForGovernmentENCompressed.pdf: background reading for using hosted generative models in government work (Lab 2.3).
