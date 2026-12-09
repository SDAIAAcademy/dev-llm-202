---
course: "Applied Natural Language Processing Engineering"
code: "DEV-LLM-202"
version: "2027.1.0"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/dev-llm-202/slides/day3.html"
---

# Applied Natural Language Processing Engineering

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
