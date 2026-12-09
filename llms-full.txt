---
course: "Applied Natural Language Processing Engineering"
code: "DEV-LLM-202"
version: "2027.1.0"
scope: "course"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/dev-llm-202/"
---

# Applied Natural Language Processing Engineering

Trace Arabic and English requests through tokenisers, embeddings and attention, then route them and extract their entities three ways, adapt an encoder in limited memory and ship a measured service

The Academy's Applied NLP course. Participants trace Arabic and English text through tokenisers, embeddings and attention, build semantic search, and solve routing and entity-extraction tasks three ways: a classical baseline, a prompted generative model and a fine-tuned encoder. They adapt a model with low-rank adapters in free notebook memory and ship a small service with a model card. The data is a stream of synthetic citizen requests to a municipality.

- **Audience:** Practitioners. Software engineers, data engineers and data scientists who put language, document and voice features into products and services.
- **Prerequisites:** FND-AIC-101 How Machine Learning Works; Trains a classifier in a notebook and reads precision, recall and F1; Setup: a laptop processor with uv, or Google Colab. Nothing downloads a model: the course ships its own small encoder. Run 00_setup_check before Day 1; see labs/README.md.
- **Case study:** The municipality's request intake (fictional, unnamed city): A city municipality receives free-text requests from citizens in English, Modern Standard Arabic and Gulf dialect, and must route each to one of eight departments and pull out where and what: district, street, landmark, asset code and date. Participants work on 2,000 synthetic requests from 687 incidents, 50 search queries and 50 parallel triples, all generated with a fixed seed; places are numbered codes, requesters are file codes and no person or place has a name.

## Outcomes

- LO1 (Awareness): Explain how tokenisation, embeddings and attention turn a sentence into a prediction, given an Arabic and an English sentence and a small encoder
- LO2 (Applied): Implement semantic search and measure recall at ten for two embedding models, given 2,000 requests and 50 labelled queries
- LO3 (Applied): Measure a classical baseline, a prompted generative model and a fine-tuned encoder against each other on a routing task, given a labelled set with eight departments
- LO4 (Applied): Implement a token-classification model that extracts named entities, given annotated bilingual requests
- LO5 (Applied): Apply low-rank and quantised low-rank adapters to fit training into limited memory, given a small open-weight model on a free notebook accelerator
- LO6 (Performance): Build a routing and extraction service with a demo interface and a model card, given a CPU latency target

## Day 1: Representing text

From characters to tokens, from tokens to vectors, from vectors to attention

#### [day1#title] Representing text

*SDAIA Academy · Applied Natural Language Processing Engineering*

Day 1: From characters to tokens, from tokens to vectors, from vectors to attention

AI Engineering Track · 3 teaching days + capstone day · 4 sessions · 4 labs · DEV-LLM-202

#### [day1#three-days-one-service] Three days to a measured service, then a defence

*The course*

- **Day 1 · Represent.** Tokenisers, Arabic normalisation, embeddings and search, attention.
- **Day 2 · Decide.** Checkpoints, baselines, a prompted model, fine-tuning; three routers in one table.
- **Day 3 · Adapt and ship.** Entities, adapters in limited memory, latency, a demo and a model card.
- **Capstone day.** Your routing and extraction service, defended in ten minutes on a held-out slice.

> **Graded labs.** Labs 1.1, 1.3, 2.4, 3.1 and 3.2 are marked from your lab note, run with your own `DLL_VARIANT`.

#### [day1#ai-policy] AI off, tutor or full, depending on the task

*How we work with AI*

- **AI-off.** Lab 1.1, the first tokenisation lab, and the supervised check.
- **AI-tutor.** The other labs: an assistant may explain, not write your code.
- **AI-full.** The capstone, which you defend live.

> **Data rule.** Only synthetic, masked text goes to a hosted model. Nothing classified Restricted or higher goes into a generative AI tool.

#### [day1#the-request-intake] A municipality's request intake, in three varieties

*Case study*

- **2,000 synthetic requests** from 687 incidents: English, Modern Standard Arabic and Gulf dialect.
- **Eight departments** to route to: roads, lighting, waste, parks, drainage, building control, food safety, traffic signs.
- **Five entity types** to extract: district, street, landmark, asset code, date.
- Places are numbered codes (`Street 215`, `District 4`); requesters are file codes. Nobody has a name.

- **One incident, two requests.** Street light LP-0412 is not working on Street 215 in District 4. عمود الإنارة LP-0412 لا يعمل في شارع 215 في الحي 4.

#### [day1#setup-check] Colab or a laptop processor; nothing to download

*Lab environment*

- Colab: open a lab from the course page; its first cell clones the repository.
- Laptop: clone, then `uv sync` in `labs/`, then open `00_setup_check.ipynb`.
- The course ships its own small encoder (about 1.6 MB): no model download, no key.

```bash
# file: terminal (laptop)
git clone https://github.com/SDAIAAcademy/dev-llm-202
cd dev-llm-202/labs
uv sync
uv run jupyter lab
```

#### [day1#agenda] Representing text

*Today*

- **Session 1 · Subword tokenisers**: How byte-pair encoding cuts text, and what that costs per language
- **Session 2 · Arabic script, diacritics and normalisation**: One word, many spellings: what to fold together before a model sees it
- **Session 3 · Embeddings, vector indexes and semantic search**: Requests as vectors, an index to search them, and recall at ten to score it
- **Session 4 · Attention and positions**: Inside one encoder layer: queries, keys, values and where word order comes from

### Session 1: Subword tokenisers

#### [day1#s1] Subword tokenisers

*Session 1*

- Explain how byte-pair encoding builds a vocabulary from merges
- Count tokens per word for English and Arabic by hand and in code
- Price the same request in three tokenisers

#### [day1#why-subwords] Models read subword pieces, not words or letters

*What a model reads*

- **Whole words**: the vocabulary never ends (spellings, typos, dialect, codes), and every unseen word is lost.
- **Letters or bytes**: nothing is lost, but sequences get long and every step of the model costs more.
- **Subwords**: frequent words stay whole, rare ones split into known pieces. A fixed vocabulary covers any text.

`Street` `light` `is` `not` `working`

`street` `li` `h` `g` `t`

The course's bilingual tokeniser on a frequent phrase and on the misspelling "streetlihgt".

#### [day1#bpe-merges] A vocabulary learnt as an ordered list of merges

*Byte-pair encoding*

1. Start from single characters.
2. Count every pair of neighbours in the training text.
3. Merge the most frequent pair into one new symbol; record the merge.
4. Repeat until the vocabulary has the size you chose.

| Rank | Merge | New symbol |
| --- | --- | --- |
| 0 | e + e | ee |
| 1 | s + t | st |
| 2 | st + r | str |
| 3 | str + ee | stree |
| 4 | stree + t | street |

> **The order is the model.** Rank 0 was the most frequent pair in training; a tokeniser applies merges in that order.

#### [day1#apply-merges] Tokenising a new word: apply the merges by rank

*Step by step*

**Characters** `s t r e e t s` → **Ranks 0 to 2** `str ee t s` → **Ranks 3 and 4** `street s`

> **Takeaway.** No merge joins `street` and `s`, so the word ends as two pieces: it costs two tokens.

#### [day1#three-tokenisers] The same request costs different amounts per tokeniser

*What it costs*

- **English-only BPE.** Learnt from English. Arabic falls apart into short pieces.
- **Bilingual BPE.** Learnt from both languages; the course encoder's tokeniser.
- **Bytes.** No vocabulary at all: every UTF-8 byte is a token. Arabic letters take two bytes.

- Hosted models are priced and limited **per token**; context windows are counted in tokens.
- Measure **tokens per word** by language and dialect before you budget a service.

#### [day1#check-tokens] What happens to a word the tokeniser never saw?

*Checkpoint*

**Question:** A citizen writes the dialect word for "it overflowed", which never occurs in the tokeniser's training text. What does a BPE tokeniser with a character base do with it?

- A. It drops the word and keeps the rest
- B. It splits the word into known smaller pieces
- C. It adds the word to its vocabulary
- D. It replaces it with the closest known word

#### [day1#lab-1-1] Compare token counts of three tokenisers on parallel text

Lab 1.1 · 35 min

Count by hand without AI, then in code, the tokens three tokenisers give for 50 English, Modern Standard Arabic and Gulf-dialect requests that say the same thing, and price the difference.

[D1_1_tokenisers.ipynb](https://sdaiaacademy.github.io/dev-llm-202/labs/D1_1_tokenisers.ipynb)

- [ ] Tokenise two words by hand from the merge list, AI off (7 min)
- [ ] Count tokens for 50 parallel triples with three tokenisers (8 min)
- [ ] Tokens per word by tokeniser and variety (7 min)
- [ ] Turn the token gap into a cost ratio for 10,000 requests (6 min)
- [ ] Find the words split worst and say why (7 min)
- [ ] ✱ Stretch: Train a fourth tokeniser on Arabic only and place it in the table

### Session 2: Arabic script, diacritics and normalisation

#### [day1#s2] Arabic script, diacritics and normalisation

*Session 2*

- Identify diacritics, tatweel, alef forms and Arabic-Indic digits in raw requests
- Implement a normaliser step by step and test each step
- Measure what normalising changes in vocabulary, tokens and duplicates

#### [day1#debrief-tokens] Arabic cost 2.8 times English in the English-only tokeniser

*Debrief · Lab 1.1*

| Tokens per word | en | msa | gulf |
| --- | --- | --- | --- |
| English-only | 1.14 | 3.85 | 3.70 |
| Bilingual | 1.14 | 1.15 | 1.79 |
| Bytes | 5.38 | 8.50 | 8.16 |

- Per request, Modern Standard Arabic cost **2.81 times** English with the English-only tokeniser and **0.84 times** with the bilingual one.
- Gulf dialect still costs more (1.18 times): the bilingual tokeniser never saw it.

Course run, variant 0: 50 parallel triples, normalised.

#### [day1#many-spellings] One Arabic word reaches you in many spellings

*Arabic script*

- **Diacritics** (short vowels, shadda, sukun) are optional and usually left out, sometimes added.
- **Tatweel** stretches a word for looks: حـاوية.
- **Letter forms** people type interchangeably: alef with or without hamza, final ة or ه, final ى or ي.
- **Digits** in Arabic-Indic form (٤١٢) or Western (412).

- **To a tokeniser these differ.** الإنارة · الانارة · الاناره · الإنَارة · الإنـارة

#### [day1#strip-marks] Remove what carries no routing information

*Normalise, step 1*

- Diacritics: the marks from fathatan to sukun, and the superscript alef.
- Tatweel: one character, only for display.
- Test each rule on its own, on a word that has the mark and one that does not.

```python
# file: the idea
MARKS = {chr(c) for c in range(0x064B, 0x0653)}
MARKS |= {"ٰ", "ـ"}  # superscript alef, tatweel

def strip(text):
    return "".join(ch for ch in text if ch not in MARKS)
```

#### [day1#fold-letters] Fold letter forms and digits to one spelling

*Normalise, step 2*

| Rule | From | To |
| --- | --- | --- |
| Alef forms | أ إ آ ٱ | ا |
| Final ta marbuta | ة | ه |
| Alef maqsura | ى | ي |
| Arabic-Indic digits | ٠ ... ٩ | 0 ... 9 |

> **One function, everywhere.** The same normaliser runs on training data, on queries and in the service. A model trained on folded text sees unfolded text as new words.

#### [day1#what-folding-loses] Folding merges words that differ only in their marks

*The price*

- **Two words, one form.** عِلْم (science) and عَلَم (flag) both become علم.
- **Usually worth it.** Requests rarely carry diacritics, and context separates most pairs. Measure what folding merges before you decide.

- Count **vocabulary**, **tokens** and **exact duplicates** before and after.
- Duplicates found after folding are a gift: they are resubmissions you could not see before.

#### [day1#normalise-where] Normalise once, at the edge, and log the version

*Where it runs*

1. **Request arrives** raw text kept as evidence
2. **Normalise** one versioned function
3. **Tokenise and model** trained on the same function

> **What goes wrong.** A changed normaliser silently shifts every score. Treat it as part of the model and retest when it changes.

#### [day1#check-normalise] Which change belongs in the normaliser?

*Checkpoint*

**Question:** A routing model is trained on folded text. Which of these steps should the shared normaliser perform before both training and service?

- A. Remove every digit from the request
- B. Translate Gulf dialect into Modern Standard Arabic
- C. Fold alef forms in the training data only
- D. Map Arabic-Indic digits to Western digits

#### [day1#lab-1-2] Normalise Arabic requests and measure the change

Lab 1.2 · 35 min

Added lab. Find the spelling variants in 1,179 Arabic requests, write the normaliser one rule at a time, and measure vocabulary size, tokens and exact duplicates before and after.

[D1_2_normalise.ipynb](https://sdaiaacademy.github.io/dev-llm-202/labs/D1_2_normalise.ipynb)

- [ ] Count the spellings of five frequent words (6 min)
- [ ] Remove diacritics and tatweel; test (7 min)
- [ ] Fold alef, ta marbuta and alef maqsura; map the digits (8 min)
- [ ] Vocabulary and tokens before and after (7 min)
- [ ] Duplicates found, and two merges that lose meaning (7 min)
- [ ] ✱ Stretch: List three Gulf-dialect words the normaliser leaves different from their Modern Standard forms

### Session 3: Embeddings, vector indexes and semantic search

#### [day1#s3] Embeddings, vector indexes and semantic search

*Session 3*

- Embed requests with a count-based model and with the course encoder
- Search a vector index for the nearest requests
- Measure recall at ten per model and per language

#### [day1#debrief-normalise] Folding halved the Arabic vocabulary

*Debrief · Lab 1.2*

- **−51.6%** distinct words: 2,256 to 1,092
- **−29.9%** tokens: 30,896 to 21,660
- **7 → 39** exact duplicates found

Course run: 1,179 Arabic requests. The word for street alone came in 31 spellings.

#### [day1#requests-as-vectors] A request becomes a vector; similar requests lie close

*Embeddings*

- An **embedding** maps a text to a fixed-length list of numbers.
- Two texts are compared by the **cosine** of their vectors: 1 is the same direction, 0 unrelated.
- Unit-length vectors make cosine a plain dot product.
- A good embedding puts an English request and its Arabic rendering close together.

Figure: Illustration in two dimensions; the course vectors have 128.

#### [day1#two-embedders] Count-based against learnt vectors

*Two ways to embed*

- **Model A: TF-IDF, reduced.** Count character n-grams, weight rare ones up, reduce to 128 dimensions with a truncated SVD. Knows spelling, not meaning; no link between languages.
- **Model B: the course encoder.** Run the encoder, average its token vectors (mean pooling), scale to unit length. Learnt from a separate corpus, with English and Arabic pairs.

> **Same size on purpose.** Both give 128 numbers per request, so the index and the search are identical and only the model differs.

#### [day1#vector-index] An index returns the nearest vectors to a query

*Vector index*

- A **flat inner-product index** compares the query with every stored vector: exact, and fast enough for thousands.
- Approximate indexes (clusters, graphs) trade a little recall for speed at millions.
- Store the request id beside each vector; the index returns positions.

```python
# file: search.py
import faiss

index = faiss.IndexFlatIP(128)      # exact, inner product
index.add(vectors)                  # float32, unit length
scores, rows = index.search(query_vectors, 10)
found = [[ids[r] for r in row] for row in rows]
```

#### [day1#recall-at-ten] Recall at ten: the share of the right answers in the first ten

*Scoring search*

- Each labelled query has a set of **relevant** requests.
- Recall at 10 = relevant found in the top 10 ÷ all relevant; average over queries.
- Report it **per language**: an average can hide a language that fails.

- **Worked example.** A query has 4 relevant requests; 3 of them appear in the top 10. Recall at 10 for that query is 3 ÷ 4 = 0.75.

#### [day1#same-incident] Find the earlier reports of the same incident

*The search task*

- 50 queries: 25 English, 25 Arabic, each a new report of an incident already in the stream.
- The same incident may be described in another language, another dialect, or by its effect.
- What makes two reports the **same incident** is often a code: the street, the district, the asset.

> **What goes wrong.** Two requests about the same kind of problem in different places look alike to any embedding. Read the misses before you blame the model.

#### [day1#check-search] What does this recall at ten tell you?

*Checkpoint*

**Question:** An embedding model reaches recall at 10 of 0.40 on English queries and 0.08 on Arabic ones. What should you report first?

- A. That it finds few earlier reports for Arabic queries
- B. That its average recall is 0.24 across languages
- C. That 40% of its English results are correct
- D. That it would pass at a cut-off of fifty

#### [day1#lab-1-3] Build and score semantic search over 2,000 requests

Lab 1.3 · 35 min

Embed the 2,000 requests with two models, index them with FAISS, run 50 labelled queries and report recall at ten per model and per language, then read three misses.

[D1_3_semantic_search.ipynb](https://sdaiaacademy.github.io/dev-llm-202/labs/D1_3_semantic_search.ipynb)

- [ ] Model A: TF-IDF reduced to 128 dimensions (6 min)
- [ ] Model B: the course encoder, mean-pooled (6 min)
- [ ] Index both with FAISS and search (6 min)
- [ ] Recall at ten per model and language (10 min)
- [ ] Read three misses and name the cause (7 min)
- [ ] ✱ Stretch: Swap the exact index for an approximate one and measure what recall it loses

### Session 4: Attention and positions

#### [day1#s4] Attention and positions

*Session 4*

- Compute one attention head by hand and check it against the model
- Explain what position embeddings add to token embeddings
- Follow a sentence from tokens to a predicted department

#### [day1#debrief-search] The encoder found more, and twice as much in Arabic

*Debrief · Lab 1.3*

| Recall at 10 | all | en | ar |
| --- | --- | --- | --- |
| A: TF-IDF + SVD | 0.12 | 0.19 | 0.05 |
| B: course encoder | 0.21 | 0.29 | 0.12 |

- Both are low: the top ten fill with the same problem in other places.
- The misses were reports in another language, or told by their effect.

Course run, variant 0: 50 queries, 2,000 requests.

#### [day1#queries-keys-values] Each token asks a question of every other token

*Attention*

- Each token vector is projected three ways: a **query**, a **key** and a **value**.
- Scores: query of one token · key of every token, divided by √d.
- Softmax turns a row of scores into weights that sum to 1.
- The output for a token is the weighted sum of the values.
- Several **heads** do this in parallel on slices of the vector; the course encoder has 4 heads in each of its 2 layers.

- **One head.** `softmax(Q·Kᵀ / √d) · V` With d = 32 per head in the course encoder.

#### [day1#one-head-by-hand] One row of attention, worked with three tokens

*Step by step*

1. **Scores** q·k for three tokens: 2.0, 1.0, 0.0
2. **Softmax** 0.67, 0.24, 0.09
3. **Mix** 0.67·v₁ + 0.24·v₂ + 0.09·v₃

> **Check.** Every row of weights sums to 1; compare your row with the model's own attention output to the second decimal.

#### [day1#positions] Attention alone ignores order; positions put it back

*Word order*

- Shuffle the tokens and attention gives the same outputs, shuffled: it has no sense of order.
- The encoder adds a learnt **position embedding** to each token embedding before the first layer.
- The course encoder learnt 64 positions: longer requests must be cut.

- **The first step.** word embedding + position embedding + segment embedding, then layer normalisation. Lab 1.4 rebuilds it and checks it equals the model's.

#### [day1#vector-to-department] A sentence becomes a department in four steps

*From vector to decision*

1. **Tokens** ids from the tokeniser
2. **Layers** embeddings, positions, two attention layers
3. **Pool** one 128-number vector
4. **Head** a score per department; the largest wins

> **Day 2** trains that last step properly and compares it with a baseline and a prompted model.

#### [day1#check-attention] What do positions change?

*Checkpoint*

**Question:** An encoder without position embeddings reads two requests with the same tokens in a different order, and mean-pools the outputs. What do you get?

- A. Two different vectors, because attention follows word order
- B. An error, because softmax needs ordered input
- C. The same vector for both requests
- D. The vector of whichever token comes first

#### [day1#lab-1-4] Trace a sentence through the small encoder

Lab 1.4 · 35 min

Added lab. Follow one Arabic and one English request through the course encoder: ids, embeddings plus positions, one attention head computed by hand and checked, the pooled vector and a linear head's department.

[D1_4_attention_trace.ipynb](https://sdaiaacademy.github.io/dev-llm-202/labs/D1_4_attention_trace.ipynb)

- [ ] Tokens, ids and embedding rows for two requests (6 min)
- [ ] Add positions and check the model's first step (6 min)
- [ ] One attention head by hand, checked against the model (10 min)
- [ ] Which tokens each token attends to (6 min)
- [ ] From the pooled vector to a department (7 min)
- [ ] ✱ Stretch: Shuffle the word order and see which numbers change

#### [day1#wrap-up] Three things to keep

*Day 1 · wrap-up*

- **Count tokens by language.** The same request costs different amounts per tokeniser and dialect; budget from measurements.
- **Normalise once.** One versioned function for training, search and service; measure what it merges.
- **Score search per language.** Recall at ten by language shows who the search fails; an average hides it.

#### [day1#next] Day 2: models that decide

*Next*

Checkpoints and their cards, baselines first, a prompted model and a fine-tuned encoder, compared in one table. Finish Lab 1.4 if needed and read the Lab 2.4 introduction.

## Day 2: Models that decide

Checkpoints, baselines, a prompted model and a fine-tuned encoder on one routing task

#### [day2#title] Models that decide

*SDAIA Academy · Applied Natural Language Processing Engineering*

Day 2: Checkpoints, baselines, a prompted model and a fine-tuned encoder on one routing task

AI Engineering Track · 3 teaching days + capstone day · 4 sessions · 4 labs · DEV-LLM-202

#### [day2#day1-recap] Yesterday text became vectors; today vectors become decisions

*Where we are*

- **Tokens** cost different amounts per language and tokeniser: measure before you budget.
- **Normalising** once, the same way everywhere, shrinks the vocabulary and finds duplicates.
- **Recall at ten** by language showed which requests search fails.
- **Attention** mixes token vectors; positions keep the order.

- **Today's question.** Which router should the intake use: rules, a classical model, a prompted model or a fine-tuned encoder? You answer with one table in Lab 2.4.

#### [day2#agenda] Models that decide

*Today*

- **Session 1 · Encoders, decoders and pretrained checkpoints**: What a checkpoint holds, what its card promises, and which kind of model suits a decision
- **Session 2 · Baselines first, and the heads on top**: Cheap baselines set the bar; a classification head and a token-classification head turn vectors into decisions
- **Session 3 · A prompted model as a zero-shot classifier**: Routing with a prompt and no training, scored with precision, recall and F1
- **Session 4 · Labels, splits and leakage; fine-tuning an encoder**: A split that leaks flatters every model; fine-tune the encoder on an honest one

### Session 1: Encoders, decoders and pretrained checkpoints

#### [day2#s1] Encoders, decoders and pretrained checkpoints

*Session 1*

- Distinguish encoder, decoder and encoder-decoder models by their attention masks
- Count a checkpoint's parameters and memory by number format
- Read a model card for its data, limits and licence

#### [day2#debrief-trace] The same request in two languages landed close together

*Debrief · Lab 1.4*

- The Arabic request became **17 tokens** with `[CLS]` and `[SEP]`; the asset code split into `LP`, `-`, `04`, `12`.
- One head rebuilt by hand matched the model's own attention weights.
- Mean-pooled, the English and Arabic requests had a cosine of **0.88**.

`عمود` `الاناره` `LP` `-` `04` `12` `لا` `يعمل` `في` `شارع` `215`

Course run, variant 0, head 0 of layer 0.

#### [day2#three-families] The attention mask decides what a model can do

*Encoders and decoders*

| Full | 1 | 2 | 3 |
| --- | --- | --- | --- |
| 1 | ● | ● | ● |
| 2 | ● | ● | ● |
| 3 | ● | ● | ● |

| Causal | 1 | 2 | 3 |
| --- | --- | --- | --- |
| 1 | ● | · | · |
| 2 | ● | ● | · |
| 3 | ● | ● | ● |

- **Encoder**: full mask, every token sees every token. One vector per token; good for classifying and tagging.
- **Decoder**: causal mask, a token sees only earlier tokens. Predicts the next token; good for generating.
- **Encoder-decoder**: a full-mask encoder reads the input, a causal decoder writes the output while attending to it; good for translating and summarising.

#### [day2#what-a-checkpoint-holds] A checkpoint is a configuration, weights, a tokeniser and a card

*Pretrained checkpoints*

- **config.json.** Layers, heads, hidden size, vocabulary, positions: enough to count parameters.
- **Weights.** Named tensors in a `safetensors` file, in one number format.
- **Tokeniser.** The vocabulary and merges the weights were trained with. Never swap it.
- **Model card.** Data, intended use, known limits, licence.

> **Count before you load.** In a BERT-style layer, attention holds four *h*×*h* matrices and the feed-forward block two *h*×*f* matrices, plus biases and normalisation; embeddings add *vocabulary*×*h* and *positions*×*h*.

#### [day2#number-formats] Memory is parameters times bytes per number

*Memory*

| Format | Bytes | 1 billion parameters |
| --- | --- | --- |
| float32 | 4 | 4 GB |
| float16 | 2 | 2 GB |
| int8 | 1 | 1 GB |
| 4-bit | 0.5 | 0.5 GB |
| Training, float32 + Adam | 16 | 16 GB |

- Training keeps the weights, their gradients and two Adam moments: **four copies**, before activations.
- Fewer bytes per number lose precision; Day 3 measures how much.

#### [day2#model-cards] Read the card for what the model was not trained on

*Model cards*

- **Training data**: languages, dialects, domains, dates.
- **Intended use** and uses it was not built for.
- **Known limits**: each one is a test to run on your own data.
- **Licence**: can you use, change and ship it?

- **The course encoder's card.** Names its own limits, among them: no Gulf dialect in training, a vocabulary of one domain, unnormalised Arabic tokenised differently. Lab 2.1 checks which of them your data hits.

#### [day2#check-masks] What can a causal row see?

*Checkpoint*

**Question:** A decoder reads a request of ten tokens. Under its causal mask, which tokens can the attention row of the third token use?

- A. All ten tokens
- B. Only the third token
- C. The first three tokens
- D. Tokens three to ten

#### [day2#lab-2-1] Read a checkpoint and its model card

Lab 2.1 · 35 min

Added lab. Open the course encoder: count its parameters layer by layer, price its memory in four number formats, let it fill a masked token, compare full and causal attention masks, and check its card.

[D2_1_checkpoint.ipynb](https://sdaiaacademy.github.io/dev-llm-202/labs/D2_1_checkpoint.ipynb)

- [ ] Config and parameters by layer, by hand and in code (8 min)
- [ ] Memory in float32, float16, int8 and 4-bit (6 min)
- [ ] Fill a masked token in both languages (6 min)
- [ ] Full against causal attention mask (8 min)
- [ ] Three limits from the card, checked on data (7 min)
- [ ] ✱ Stretch: Find which of the card's limits your later labs will hit first

### Session 2: Baselines first, and the heads on top

#### [day2#s2] Baselines first, and the heads on top

*Session 2*

- Build a majority, a keyword and a TF-IDF baseline for routing
- Distinguish a sequence-classification head from a token-classification head
- Report macro F1 per class and per language

#### [day2#debrief-checkpoint] Two thirds of the course encoder is its embedding table

*Debrief · Lab 2.1*

| Measure | Value |
| --- | --- |
| Parameters (without the masked-token head) | 785,536 |
| Embeddings | 66% |
| float32 / 4-bit | 3.14 / 0.39 MB |
| Training, float32 + Adam | 12.57 MB |

| Card limit | On the 2,000 requests |
| --- | --- |
| No Gulf dialect in training | 17.7% are Gulf |
| Arabic-Indic digits | 32.5% of Arabic requests |
| 64 positions | longest: 48 tokens |

Course run, variant 0.

#### [day2#baselines-first] Set the bar with cheap routers before any model

*Baselines*

- **Majority.** Always the most frequent department. The floor: anything below it is broken.
- **Keyword rules.** A word list per department in two languages. Readable, and easy to fool.
- **TF-IDF + logistic regression.** Weighted word or character counts, then a linear model. Trains in seconds.

- A model earns its cost only by the margin it adds **over the best baseline**, per class and per language.

#### [day2#character-ngrams] Character n-grams survive spelling variation

*Features*

- **Word features** treat `الاناره` and `والاناره` as unrelated words.
- **Character n-grams** (pieces of 2 to 5 letters) share most of their pieces, so a prefix or a typo costs a little, not everything.
- The same holds for English typos and for asset codes.

`الا` `لان` `انا` `نار` `اره`

`وال` `الا` `لان` `انا` `نار` `اره`

Three-letter pieces of a word with and without the prefix و.

#### [day2#two-heads] One decision per request, or one label per token

*Heads on an encoder*

- **Sequence classification.** One linear layer on the `[CLS]` (or pooled) vector: eight scores, one per department. Used for routing (Lab 2.4).
- **Token classification.** One linear layer on every token's vector: a tag per token, such as `B-STREET`, `I-STREET`, `O`. Used for entities (Lab 3.1).

> **Same encoder, different head.** The body is shared; only the last layer and the loss change.

#### [day2#per-class-f1] Accuracy hides the small departments; report F1 per class

*Scoring a router*

- **Precision**: of the requests sent to a department, the share that belonged there.
- **Recall**: of the requests that belonged there, the share that arrived.
- **F1**: their harmonic mean, low if either is low.
- **Macro F1**: the plain mean over departments, so food safety counts as much as roads.

- **And by language.** Score English, Modern Standard Arabic and Gulf dialect apart. A router can be good on average and poor for the citizens who write in dialect.

#### [day2#confusion-matrix] The confusion matrix says which departments are mixed up

*Reading errors*

- Rows: the true department. Columns: the predicted one. The diagonal is correct.
- A large cell off the diagonal is a **pair** to read: are the requests ambiguous, mislabelled or misread?
- Read ten requests from the largest cell before changing anything.

- **Ambiguity is real.** Water on a road may be drainage or roads; an overflowing container in a street may be waste or roads. Some confusions belong to the task, not to the model.

#### [day2#check-baseline] Which number shows the problem?

*Checkpoint*

**Question:** A router scores 93% accuracy on a test set where one department holds 3% of the requests. Its recall on that department is zero. Which figure would have shown this at once?

- A. Macro F1 over the departments
- B. Micro F1 over all requests
- C. The training loss at the last epoch
- D. Accuracy on a test set twice as large

#### [day2#lab-2-2] Baselines before any model

Lab 2.2 · 35 min

Added lab. Route the test requests with a majority rule, keyword rules and TF-IDF with logistic regression on words and on character n-grams, and report per-class and per-language F1.

[D2_2_baselines.ipynb](https://sdaiaacademy.github.io/dev-llm-202/labs/D2_2_baselines.ipynb)

- [ ] Majority class and its F1 (5 min)
- [ ] Keyword rules in two languages (8 min)
- [ ] TF-IDF on words and on character n-grams (9 min)
- [ ] Per-class and per-language F1 (7 min)
- [ ] Read the confusion matrix (6 min)
- [ ] ✱ Stretch: Find training requests whose label disagrees with their text

### Session 3: A prompted model as a zero-shot classifier

#### [day2#s3] A prompted model as a zero-shot classifier

*Session 3*

- Write a routing prompt with department descriptions and a closed label set
- Parse and validate a generative model's answer into one label
- Compute precision, recall and F1 per class, and macro against micro

#### [day2#debrief-baselines] Character n-grams set the bar at a macro F1 of 0.846

*Debrief · Lab 2.2*

| Router | Macro F1 | Gulf dialect |
| --- | --- | --- |
| Majority | 0.033 | 0.03 |
| Keywords | 0.735 | 0.82 |
| Words | 0.802 | 0.76 |
| Characters | 0.846 | 0.74 |

- The best baseline is weakest on **Gulf dialect**; the keyword rules are strongest there.
- Largest confusion: **14 waste requests sent to roads**, all indirect English phrasings such as "bags pile up next to the houses".

Course run: 410 test requests, split by citizen file. Words and characters: TF-IDF with logistic regression.

#### [day2#prompt-as-classifier] A prompt can route without training, if the answer is closed

*Zero-shot routing*

- **System message**: the task, the eight codes with one line each, and "answer with one code only".
- **User message**: the request, fenced as data, so text inside it is never read as an instruction.
- **Settings**: temperature 0 and a few output tokens.

```text
# file: routing prompt (shape)
system: Route a municipal request to one
department. Codes: ROADS roads and pavements ...
SIGNS traffic signs and signals ...
Answer with the code only.
user: <request>…masked text…</request>
```

#### [day2#mask-before-it-leaves] Mask identifiers before any text leaves the machine

*Responsible use*

- Requests carry **contact numbers and file codes**: personal data under the Personal Data Protection Law.
- Replace them with `[PHONE]` and `[FILE]` first, and prove none remain.
- Nothing classified Restricted or higher goes into a generative AI tool, masked or not.

- **In this course.** Every request is synthetic and the contact numbers use a prefix no country has. Masking is still required and still checked: it is the habit you take to real data.

#### [day2#parse-and-validate] Parse every answer into one of eight codes, or into UNKNOWN

*Answers into labels*

1. **Raw answer** free text, maybe with a sentence around the code
2. **Parse** upper-case, find the codes that occur
3. **Validate** exactly one code, or `UNKNOWN`
4. **Score** `UNKNOWN` counts as wrong

> **Label the source.** A prompt the cache has not seen, with live calls off, gets a scripted keyword stand-in. Its rows are marked `standin` and are never reported as the model's.

#### [day2#f1-by-hand] Precision, recall and F1 from three counts

*By hand*

- **A router and the drainage department.** It sends 30 requests to drainage; 24 belong there. Drainage has 40 requests in all.

| Measure | Formula | Value |
| --- | --- | --- |
| Precision | 24 / 30 | 0.80 |
| Recall | 24 / 40 | 0.60 |
| F1 | 2 × 0.80 × 0.60 / 1.40 | 0.69 |

> **Macro against micro.** Macro averages the per-class F1; micro pools the counts of all classes first, and for one label per request equals accuracy.

#### [day2#check-prompt] The model answered in a sentence

*Checkpoint*

**Question:** Asked for one code, the hosted model answers "This is probably DRAIN, though it could be ROADS." What should the parser return?

- A. DRAIN, the first code in the answer
- B. ROADS, the last code in the answer
- C. Nothing yet: retry until one code comes back
- D. UNKNOWN, scored as a wrong answer

#### [day2#lab-2-3] A prompted model as a zero-shot router

Lab 2.3 · 35 min

Added lab. Mask identifiers, route test requests with a free hosted model through a cached client, parse each answer into one of eight labels, and compute precision, recall and F1 by hand and with a library.

[D2_3_zero_shot.ipynb](https://sdaiaacademy.github.io/dev-llm-202/labs/D2_3_zero_shot.ipynb)

- [ ] Mask phone and file numbers before anything leaves (6 min)
- [ ] A routing prompt with a closed label set (7 min)
- [ ] Run it, parse and validate the answers (8 min)
- [ ] Precision, recall and F1 by hand for one class (7 min)
- [ ] Macro and micro F1, tokens and latency (7 min)
- [ ] ✱ Stretch: Add two examples to the prompt and measure the change and the extra tokens

### Session 4: Labels, splits and leakage; fine-tuning an encoder

#### [day2#s4] Labels, splits and leakage; fine-tuning an encoder

*Session 4*

- Detect leakage from resubmitted requests across a random split
- Fine-tune the course encoder for routing on a split by citizen file
- Compare three routers on per-class F1, latency and cost in one table

#### [day2#debrief-prompted] The hosted model routed all 150 answered requests correctly

*Debrief · Lab 2.3*

| Measure | Course run |
| --- | --- |
| Answered by the hosted model | 150 of 410 |
| Macro F1, every variety and phrasing | 1.00 |
| Answers outside the eight codes | 0 |
| Tokens per request | 234 |
| Median time per call | 3.9 s |

- All **50 indirect** requests among them were routed right: the kind the baselines found hardest.
- Perfect here describes **synthetic, templated** requests: measure again on real ones before trusting it.
- Every request left the machine, masked first, at one answer every 45 seconds on the free tier.

Course run of the Lab 2.3 prompt: 150 test requests, departments taken in turn. Times are of the original network calls.

#### [day2#resubmissions-leak] A random split lets resubmitted requests grade memory

*Splits*

- Citizens send the same request again: "Again: …", "مرة أخرى: …".
- A **random split** can put one copy in training and the other in the test set. The model has seen the answer.
- A **split by citizen file** keeps all of a citizen's requests on one side, as in real use.

1. **Random** copies on both sides: a flattering score
2. **By citizen file** new citizens only: the score you can promise

#### [day2#fine-tuning] Fine-tuning moves every weight a little toward the task

*Fine-tuning*

- Put a sequence-classification head on the encoder and train **all** weights with cross-entropy.
- Small learning rate (here 3 × 10-4), a few epochs, batches of 32.
- Train on the training split only; choose settings on the development split; touch the test split once.

- **What it cannot fix.** A phrasing that never occurs in training. If every training request names the problem directly, a request that only describes its effect is new to the model.

#### [day2#one-table] Decide with one table: quality, speed and cost together

*Comparing routers*

| Column | What goes in it, for each router |
| --- | --- |
| Macro F1 | over the eight departments, on the same test requests |
| By variety | macro F1 for English, Modern Standard Arabic and Gulf dialect |
| Indirect | macro F1 on requests that describe an effect |
| ms per request | processor time here, or network time: say which |
| Per 1,000 requests | processor seconds, or tokens sent |

> **A recommendation names one number.** "Use X for Y, because Z": the number that decided it, and what you would measure next.

#### [day2#check-split] Which score goes in the report?

*Checkpoint*

**Question:** A team scores its router on a random split and on a split by citizen file. Many citizens resubmit their requests. Which score should the team promise the intake?

- A. The random split's, because it is higher
- B. The split by citizen file's
- C. The average of the two
- D. The training-set score, because it uses the most data

#### [day2#review-day2] Day 2 in one question

*Review*

**Question:** A sequence-classification head and a token-classification head sit on the same encoder. What differs between them?

- A. They need different tokenisers
- B. Only the token head can be fine-tuned
- C. The token head needs a causal mask
- D. The last layer and what it labels: one request, or every token

#### [day2#lab-2-4] Route requests three ways and compare

Lab 2.4 · 35 min

Measure the leak of a random split, fine-tune the course encoder on the split by citizen file, and put the baseline, the prompted model and the fine-tuned encoder in one table of per-class F1, latency and cost.

[D2_4_three_ways.ipynb](https://sdaiaacademy.github.io/dev-llm-202/labs/D2_4_three_ways.ipynb)

- [ ] Random against group split: measure the leak (7 min)
- [ ] Fine-tune the encoder on the group split (10 min)
- [ ] Score all three on the same test set (6 min)
- [ ] Latency per request and cost per 1,000 (6 min)
- [ ] One table and a recommendation (6 min)
- [ ] ✱ Stretch: Find the class where the three routers disagree most and read five of its requests

#### [day2#wrap-up] Three things to keep

*Day 2 · wrap-up*

- **Baselines first.** A model is worth its margin over the best cheap router, per class and per language.
- **Split by citizen.** A split that leaks flatters every model; promise the score on new citizens.
- **Close the answer.** Mask, fence, parse and validate; never report a stand-in as a model.

#### [day2#next] Day 3: adapting and shipping

*Next*

Entities on every token, adapters that fit training into little memory, and a service timed on a processor with a demo and a model card.

## Day 3: Adapting and shipping

Entities, adapters in limited memory, and a service measured on a processor

#### [day3#title] Adapting and shipping

*SDAIA Academy · Applied Natural Language Processing Engineering*

Day 3: Entities, adapters in limited memory, and a service measured on a processor

AI Engineering Track · 3 teaching days + capstone day · 4 sessions · 4 labs · DEV-LLM-202

#### [day3#agenda] Adapting and shipping

*Today*

- **Session 1 · Token classification for entities**: Labels on every token, scored on whole entities
- **Session 2 · Low-rank adapters**: Freeze the model, train two thin matrices, and count what that saves
- **Session 3 · Quantised low-rank adapters**: Store the frozen weights in four bits and train the adapter on top
- **Session 4 · CPU latency and a demo**: One function for routing and extraction, timed on a processor, served with a demo and documented in a card

### Session 1: Token classification for entities

#### [day3#s1] Token classification for entities

*Session 1*

- Mask personal identifiers before any training
- Align word-level entity labels to subword tokens
- Score extraction at entity level and list its errors

#### [day3#debrief-three-ways] The prompted model scored 1.00; the encoder trailed the baseline

*Debrief · Lab 2.4*

| Router | Macro | Gulf | Indirect |
| --- | --- | --- | --- |
| Baseline | 0.852 | 0.61 | 0.49 |
| Prompted | 1.000 | 1.00 | 1.00 |
| Encoder | 0.708 | 0.78 | 0.15 |

- Re-split inside the training split, random: **55** held-out requests had a near-duplicate in training; by citizen file: **7**. The baseline scored 0.967 against 0.953 there.
- Both trained routers fail most on **indirect** requests: the training split holds none.
- Median time per request: 2.2 ms for the baseline and 18.2 ms for the encoder on a processor; 3.9 s for the prompted model over the network.

Course run, variant 0: the 150 test requests the hosted run answered. Times are machine dependent.

#### [day3#mask-before-training] Mask identifiers before training, not only at the service

*Personal data*

- A model can memorise what it trains on; logs and checkpoints keep what passes through them.
- Mask contact numbers and file codes in the training data, keep the entity spans aligned, and **prove none remain**.
- The Personal Data Protection Law (Article 11) limits personal data to the minimum necessary for the purpose: the router needs the problem and the place, not the person.

- **Keep the spans right.** Replacing a number with `[PHONE]` shifts every character after it. Apply the replacements from right to left, or move the spans with them.

#### [day3#bio-on-subwords] Entity spans become one tag per subword piece

*Token classification*

| Piece | Tag |
| --- | --- |
| `[CLS]` | ignored (-100) |
| `Street` | B-STREET |
| `3` | I-STREET |
| `07` | I-STREET |
| `is` | O |
| `[SEP]` | ignored (-100) |

- **B-** begins an entity, **I-** continues it, **O** is outside every entity.
- Use the tokeniser's character offsets to place each piece inside or outside a span.
- Special tokens get `-100`: the loss and the scores ignore them.

#### [day3#entity-level] Score whole entities, not tokens

*Scoring extraction*

- Most tokens are `O`, so **token accuracy** is high even for a poor extractor.
- **Entity-level F1** counts an entity as found only when its type and both boundaries match.
- Report it by type and by language: the weakest type is the one staff will notice.

- **Error kinds.** **Missed**: no prediction. **Extra**: a prediction with no entity. **Boundary**: right type, wrong span. **Type**: right span, wrong type.

#### [day3#check-entities] Found or not found?

*Checkpoint*

**Question:** The gold entity is `District 12` (DIST). The extractor tags `District 12 near` as one DIST entity. How does entity-level scoring count it?

- A. As found, because the type matches and it covers the gold span
- B. As a boundary error: one miss and one extra
- C. As a type error
- D. As two thirds found, one per matching piece

#### [day3#lab-3-1] Train an entity extractor and inspect errors

Lab 3.1 · 35 min

Mask identifiers, convert entity spans to BIO labels on subwords, fine-tune a token-classification head on the course encoder, and report entity-level F1 by type and language with an error list.

[D3_1_entities.ipynb](https://sdaiaacademy.github.io/dev-llm-202/labs/D3_1_entities.ipynb)

- [ ] Mask identifiers and prove none remain (6 min)
- [ ] Spans to word labels to subword labels (8 min)
- [ ] Fine-tune the token-classification head (8 min)
- [ ] Entity-level F1 by type and language (6 min)
- [ ] An error list: missed, extra, wrong boundary, wrong type (7 min)
- [ ] ✱ Stretch: Add a rule for asset codes and compare it with the model on that type

### Session 2: Low-rank adapters

#### [day3#s2] Low-rank adapters

*Session 2*

- Implement a low-rank adapter around a frozen linear layer
- Count trainable parameters and training memory
- Compare an adapter run with full fine-tuning on the same split

#### [day3#debrief-entities] Entity F1 of 0.964; almost every error was an extra entity

*Debrief · Lab 3.1*

| Type | F1 | Variety | F1 |
| --- | --- | --- | --- |
| DIST | 0.98 | en | 0.951 |
| STREET | 1.00 | msa | 0.975 |
| LANDMARK | 0.93 | gulf | 0.974 |
| ASSET | 1.00 |  |  |
| DATE | 0.92 |  |  |

- Token accuracy 0.990, entity F1 0.964: weakest on English, the variety with the indirect phrasings.
- **68 extra** entities, **2** wrong boundaries, no misses: 38 of the extras were DATE tags on ordinary words of indirect requests.

Course run, variant 0: 410 test requests.

#### [day3#why-adapters] Full fine-tuning keeps four copies of every weight

*Limited memory*

- Weights, gradients and two Adam moments: 16 bytes per parameter in float32.
- A free notebook accelerator has about 15 GB: full fine-tuning stops at well under 1 billion parameters.
- **Adapters** freeze the model and train a few small added matrices: gradients and optimiser state exist only for those.

- **And for shipping.** One frozen base serves every department's task; each task ships only its adapter.

#### [day3#lora] Learn a small correction to a frozen weight

*Low-rank adaptation*

> **Output** = *x*·*W*T + (*α*/*r*) · *x*·*A*T·*B*T

- *W* (out × in) is frozen.
- *A* (*r* × in) starts random; *B* (out × *r*) starts at zero, so training starts from the base model.
- The rank *r* is small: 4, 8, 16.

| A 768 × 768 projection | Trained numbers |
| --- | --- |
| Full matrix | 589,824 |
| Rank-8 adapter: 8 × (768 + 768) | 12,288 |

#### [day3#where-adapters-go] Wrap the attention projections; keep the new head trainable

*Placement*

1. **Frozen** embeddings, key, feed-forward
2. **Adapters** on query and value in every layer
3. **Trainable** the pooler and the classification head

> **Fold for serving.** After training, *W* + (*α*/*r*)·*B*·*A* is one matrix of the original shape: the merged layer runs as fast as the original.

#### [day3#peft-in-practice] PEFT does the wrapping from a configuration

*In practice*

```python
# file: adapters with PEFT
from peft import LoraConfig, get_peft_model

config = LoraConfig(r=8, lora_alpha=16,
                    target_modules=["query", "value"],
                    modules_to_save=["classifier"],
                    task_type="SEQ_CLS")
model = get_peft_model(model, config)
model.print_trainable_parameters()
```

- The same choices as the lab: rank, alpha, which projections, which new layers train.
- Save and load only the adapter; merge it into the base for serving.
- Write the layer by hand once (Lab 3.2), so that the configuration is not a black box.

#### [day3#check-lora] What does the adapter save?

*Checkpoint*

**Question:** You train a model with low-rank adapters instead of full fine-tuning. Which memory shrinks the most?

- A. The memory for the model's weights
- B. The memory for activations
- C. The memory for the tokeniser
- D. Gradients and optimiser state

#### [day3#lab-3-2] Adapt a model with low-rank adapters

Lab 3.2 · 35 min

Write a low-rank adapter layer, wrap the encoder's attention projections, train the router with it and with full fine-tuning, and compare trainable parameters, training memory and F1.

[D3_2_lora.ipynb](https://sdaiaacademy.github.io/dev-llm-202/labs/D3_2_lora.ipynb)

- [ ] A low-rank adapter layer and its test (8 min)
- [ ] Wrap the query and value projections; freeze the rest (6 min)
- [ ] Train with the adapter (7 min)
- [ ] Full fine-tuning on the same split (6 min)
- [ ] Memory and scores in one table (8 min)
- [ ] ✱ Stretch: Try ranks 2, 8 and 32 and plot F1 against trainable parameters

### Session 3: Quantised low-rank adapters

#### [day3#s3] Quantised low-rank adapters

*Session 3*

- Quantise weights to four bits by blocks and measure the error
- Train an adapter on a quantised frozen base
- Choose the configuration that fits a memory budget

#### [day3#debrief-lora] 3% of the parameters trained, the same macro F1

*Debrief · Lab 3.2*

| Run | Trained | Grad + Adam | F1 |
| --- | --- | --- | --- |
| Adapter | 25,736 | 0.31 MB | 0.704 |
| Full | 803,080 | 9.64 MB | 0.679 |

- Gradient and optimiser memory fell **31-fold**; the frozen weights (3.2 MB) are held in both runs.
- The file to ship: **0.11 MB** for the adapter against 3.23 MB for the fully fine-tuned model.
- The 0.025 gap in F1 is one run each: within what another seed could move.

Course run, variant 0: a rank-8 adapter against full fine-tuning; F1 is macro F1. Training times are machine dependent and not compared here.

#### [day3#blockwise-quantisation] Four bits by blocks: one scale per block, fifteen levels

*Quantisation*

1. Cut the weights into blocks.
2. Scale = the block's largest absolute value ÷ 7.
3. Code = the nearest whole number of scales, from −7 to 7.
4. Back = code × scale; the error is at most half a scale.

| Weight | 0.21 | −0.07 | 0.02 | −0.14 |
| --- | --- | --- | --- | --- |
| ÷ 0.03 | 7 | −2.33 | 0.67 | −4.67 |
| Code | 7 | −2 | 1 | −5 |
| Back | 0.21 | −0.06 | 0.03 | −0.15 |

#### [day3#block-size] Smaller blocks: less error, more scales to store

*Trade-off*

- Each code is half a byte; each scale is a float16, two bytes, per block.
- Blocks of 64 add 2 / 64 bytes per weight: about 0.53 bytes in all, against 4 in float32.
- Smaller blocks follow the local range of the weights; the error falls, the scales cost more.

- **QLoRA's recipe.** A 4-bit frozen base in blocks of 64, adapters in a higher precision, and the weights dequantised on the fly for each forward pass.

#### [day3#qlora-on-an-accelerator] On a notebook accelerator, the library quantises the base for you

*In practice*

```python
# file: 4-bit base with an adapter
bnb = BitsAndBytesConfig(load_in_4bit=True,
          bnb_4bit_quant_type="nf4",
          bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForSequenceClassification.from_pretrained(
          MODEL_ID, num_labels=8, quantization_config=bnb)
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, config)
```

- bitsandbytes stores the frozen base in 4 bits on the accelerator; PEFT adds the adapters.
- This needs an accelerator and a model download, so the course labs do the same steps by hand on its small encoder, on a processor.

#### [day3#memory-budget] Choose the configuration that fits the budget

*Planning*

| 3 billion parameters, 8 GB budget | Before activations | Fits? |
| --- | --- | --- |
| Full fine-tuning, float32 + Adam (16 bytes) | 48 GB | no |
| Adapter on a float16 base (2 bytes) | 6 GB + adapter | tight |
| Adapter on a 4-bit base (about 0.53 bytes) | 1.6 GB + adapter | yes |

> **The saving is memory, not time.** Dequantising in every step adds work; a 4-bit run is not faster.

#### [day3#check-quantise] Why a scale per block?

*Checkpoint*

**Question:** Why does 4-bit quantisation keep one scale per block of weights rather than one scale for the whole matrix?

- A. One large weight would widen the step for every weight
- B. Blocks make the stored file smaller
- C. Blocks make dequantising faster
- D. The adapter needs blocks to train

#### [day3#lab-3-3] Fit training into a memory budget

Lab 3.3 · 35 min

Added lab. Quantise the encoder's frozen weights to four bits by blocks, measure the rounding error, train an adapter on the quantised base, and pick the configuration that fits a stated memory budget.

[D3_3_qlora.ipynb](https://sdaiaacademy.github.io/dev-llm-202/labs/D3_3_qlora.ipynb)

- [ ] Blockwise 4-bit quantisation by hand (8 min)
- [ ] Rounding error by block size (6 min)
- [ ] A frozen quantised layer with an adapter (7 min)
- [ ] Train and score on the router task (7 min)
- [ ] Which configuration fits the budget (7 min)
- [ ] ✱ Stretch: Quantise the embeddings too and measure what the scores lose

### Session 4: CPU latency and a demo

#### [day3#s4] CPU latency and a demo

*Session 4*

- Measure median and 95th percentile latency on a processor
- Serve routing and extraction behind a small web service with a demo page
- Write a model card with results by class and language

#### [day3#debrief-qlora] A 4-bit base cost 0.007 macro F1 against a float32 base

*Debrief · Lab 3.3*

| Block | Mean error | Bytes per weight |
| --- | --- | --- |
| 16 | 0.0036 | 0.625 |
| 64 | 0.0047 | 0.531 |
| 256 | 0.0058 | 0.508 |
| Whole matrix | 0.0080 | 0.500 |

- Adapters on the 4-bit base: macro F1 **0.696**, against 0.704 on float32 (Lab 3.2).
- One 4-bit layer's output was within **10%** of the float layer's on random input.
- For 7 billion parameters and 16 GB, only the adapter runs fit; the 4-bit base leaves the most room.

Course run, variant 0: the first query projection of the course encoder.

#### [day3#latency] Compare the 95th percentile with the target, not the median

*Processor latency*

- Time **one request at a time** on one thread, as the service will see them, after a warm-up.
- The **median** is the typical request; the **95th percentile** is the slow one in twenty, which staff notice.
- Say where you measured: the machine, the threads and the load. Timings are machine dependent.

- **Example.** Median 12 ms, 95th percentile 65 ms, target 50 ms: the target is **not** met, although the median looks comfortable.

#### [day3#predict-and-review] Mask, route, extract, and hand unsure requests to a person

*One function*

1. **Mask** numbers and file codes
2. **Normalise** the Day 1 function
3. **Route** department and confidence
4. **Extract** district, street, landmark, asset, date

> **Below the threshold, a person decides.** The service sends low-confidence requests to intake staff instead of guessing; the share it sends is a figure for the model card.

#### [day3#small-service] A small service, a demo page and a smoke test

*Serving*

- One endpoint, `POST /predict`, and a page that calls it.
- Listen on `127.0.0.1`: a demo, not a hardened public service.
- Refuse empty or oversized text; never log the request text or an identifier.
- A **smoke test** starts the service, sends a request and checks the answer's fields.

- **Tools.** The lab uses the standard library's HTTP server so that nothing is installed; Gradio or Streamlit give a richer demo in a few lines for the capstone.

#### [day3#service-card] The service's model card says where it is weaker

*Documentation*

- **Intended use**: suggest a department and list places and assets to intake staff. Not for decisions about citizens.
- **Results** by department and by variety, with the weaker variety named and its figure.
- **Data handling**: identifiers masked before training and never logged.
- **Limits**, and who decides when the service is unsure.

- **Segregation of duties.** The service suggests; intake staff confirm the routing. The person who signs off the model card is not the person who trained the model.

#### [day3#capstone-kickoff] Your service for next month's requests, defended in ten minutes

*Capstone*

- 600 synthetic requests of next month, with more Gulf dialect: `labs/capstone/`.
- Submit a public repository: the three-way comparison, extraction, an adapter run, the service and demo, a model card, training logs and the commit history kept.
- Defence: **6 minutes** of talk, then **4** of questions on a held-out slice you have not seen.

| Criterion | Weight |
| --- | --- |
| Three-way routing comparison | 25 |
| Entity extraction | 20 |
| Adaptation | 15 |
| Service and demo | 20 |
| Model card and responsible use | 20 |

#### [day3#review-day3] Day 3 in one question

*Review*

**Question:** Your service meets the latency target, but its model card shows Gulf-dialect routing well below the other varieties. What belongs in the card?

- A. The macro F1 over all varieties only
- B. Results with the Gulf requests removed
- C. The Gulf figure named as the weaker variety, with who decides when the service is unsure
- D. The latency, since the target is met

#### [day3#lab-3-4] Serve, time and document the service

Lab 3.4 · 35 min

Added lab, and the capstone's start. Join the supplied router and extractor in one function, time it against a processor latency target, serve it with a demo page, and write a model card with results by class and language.

[D3_4_service.ipynb](https://sdaiaacademy.github.io/dev-llm-202/labs/D3_4_service.ipynb)

- [ ] One predict function: route and extract (6 min)
- [ ] Median and 95th percentile latency against the target (7 min)
- [ ] A small web service with a demo page (8 min)
- [ ] A smoke test through the service (5 min)
- [ ] The model card: results by class and language (9 min)
- [ ] ✱ Stretch: Batch requests and measure throughput against latency

#### [day3#wrap-up] Three things to keep

*Day 3 · wrap-up*

- **Entities whole.** Score extraction by entity, type and language, and read the errors by kind.
- **Memory by arithmetic.** Count bytes per parameter before you choose full fine-tuning, an adapter or a 4-bit base.
- **A card that says where.** The 95th percentile against the target, results by variety, and a person for the unsure cases.

#### [day3#next] Capstone day: your service, defended

*Next*

Ten minutes each: six of talk, four on a held-out slice. Bring the repository, the demo command and the model card.

## Capstone: Capstone: a routing and extraction service and its defence

Ten-minute defences: six minutes of talk, four of questions on a held-out slice

#### [capstone#title] Capstone: a routing and extraction service and its defence

*SDAIA Academy · Applied Natural Language Processing Engineering*

Capstone: Ten-minute defences: six minutes of talk, four of questions on a held-out slice

AI Engineering Track · 3 teaching days + capstone day · 6 min talk and demo · 4 min Q&A · DEV-LLM-202

#### [capstone#agenda] How the day runs

*Capstone day*

- **Opening and final preparation**: the Lab 3.4 debrief, the rubric, the rules, a rehearsal on a slice of your own
- **Sixteen defences**: six minutes of talk, four of questions on a held-out slice
- **Review and the follow-up task**: what the defences showed, then the tracked task

#### [capstone#debrief-service] The supplied service met the latency target with room to spare

*Debrief · Lab 3.4*

| Measure | Course run |
| --- | --- |
| Median latency, one thread | 4 ms |
| 95th percentile (target 50 ms) | 7 ms |
| Routing macro F1, test split | 0.73 |
| Sent to a person (confidence below 0.6) | 22% |

- Fast enough is not good enough: one request in five still went to staff.
- The card named the weaker variety and the weakest department from the figures, not by hand.

Course run on one machine; latency is machine dependent.

#### [capstone#what-you-hand-in] A public repository, with its history and logs kept

*What the assessor already has*

- **1 · Three routers.** Baseline, prompted model, fine-tuned encoder: per-class F1 by language, latency and cost in one table.
- **2 · Entities.** Entity-level F1 by type and language, with an error list.
- **3 · An adapter.** Low-rank or quantised, with memory and scores against full fine-tuning.
- **4 · The service.** 95th percentile against the target, a smoke test, a demo that starts from one command.
- **5 · The model card.** Results by class and language, the weaker variety named, masking before training.
- **6 · The evidence.** Training logs and the commit history, not squashed.

#### [capstone#rubric] The rubric

*How the capstone is scored*

| Item | Value |
| --- | --- |
| Three-way routing comparison, leak-free split | 25% |
| Entity extraction by type and language | 20% |
| Adaptation: memory and scores | 15% |
| Service: latency, smoke test, demo | 20% |
| Model card and responsible use | 20% |

> **Every figure comes from a run.** Say which command produced it and on which machine.

#### [capstone#rules] Your service, your figures, your explanation

*Three rules for today*

- **AI-full, defended.** An assistant may have written any of it. You explain every line the assessor points at.
- **Synthetic and masked only.** No key, no .env file and no real personal data in the repository; only masked text went to a hosted model.
- **No stand-in as a model.** A figure from the scripted stand-in is labelled as such, never reported as the prompted model's.

#### [capstone#format] Ten minutes for each defence

*Format*

- **Six minutes of talk.** The table that decided your router, the extractor's weakest type, what the adapter saved, the latency you measured, and the card's limits.
- **Four minutes of questions.** The assessor hands you a held-out slice. You run your service on it, the assessor scores it, and you explain three of its errors.

> **Have it ready.** A clean clone open, the service started, and the command that writes predictions for a file.

#### [capstone#running-order] Defences 1 to 8

*Running order*

| # | Participant | Repository |
| --- | --- | --- |
| 1 |  |  |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |
| 7 |  |  |
| 8 |  |  |

#### [capstone#running-order-2] Defences 9 to 16

*Running order*

| # | Participant | Repository |
| --- | --- | --- |
| 9 |  |  |
| 10 |  |  |
| 11 |  |  |
| 12 |  |  |
| 13 |  |  |
| 14 |  |  |
| 15 |  |  |
| 16 |  |  |

#### [capstone#final-prep] Final preparation · 45 minutes

*Before the first defence*

Rehearse the six minutes once, start the service from a clean clone, and score it on a file of your own.

#### [capstone#now-presenting] Talk

*Now defending*

##### Held-out slice and questions

#### [capstone#review] What the defences showed

*Trainer review*

- **Strongest patterns.** What several services got right.
- **Common gaps.** What most services would fix next.
- **One surprise.** An error or a design nobody expected.

#### [capstone#follow-up] Take one part of the service further

*The tracked follow-up task · three hours*

- **Within four weeks, one of two:** run the adaptation recipe of Session 3.3 on a free notebook accelerator with a small open-weight model of your choice, or repeat the three-way comparison on an approved text task from your own work
- **Hand in:** the table you produced, the memory or latency you measured, and one page on what changed against the course figures
- **Never:** real personal data in a public repository, or Restricted data in a generative AI tool

#### [capstone#what-next] Keep going

*After the course*

- **Your service stays yours:** keep it reproducible and add the next measurement you named today
- **Fine-tuning, distillation and small models:** DEV-LLM-301
- **Arabic and multilingual language applications:** DEV-LLM-302

#### [capstone#thanks] Thank you

*SDAIA Academy*

Applied Natural Language Processing Engineering
