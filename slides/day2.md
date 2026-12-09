---
course: "Applied Natural Language Processing Engineering"
code: "DEV-LLM-202"
version: "2027.1.0"
deck: "day2"
day: 2
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/dev-llm-202/slides/day2.html"
---

# Applied Natural Language Processing Engineering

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
