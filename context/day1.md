---
course: "Applied Natural Language Processing Engineering"
code: "DEV-LLM-202"
version: "2027.1.0"
deck: "day1"
day: 1
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/dev-llm-202/slides/day1.html"
---

# Applied Natural Language Processing Engineering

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
