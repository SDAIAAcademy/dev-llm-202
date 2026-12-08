"""Build the course's own small encoder and its tokenisers. Run once by the course authors; the
labs load the files it writes, so no participant downloads a model.

    cd labs
    uv run python _tools/pretrain_encoder.py

What it does, on a laptop processor in about a quarter of an hour:
1. Generates a separate pretraining corpus with the case generator (another seed, English and
   Modern Standard Arabic only: no Gulf dialect, on purpose) and normalises it.
2. Trains two BPE tokenisers on it: 'bilingual' (both languages, the encoder's) and 'en_only'.
3. Trains a 2-layer BERT-style encoder from random weights with two objectives: masked-token
   prediction, and a translation-ranking loss that pulls an English request and its Arabic
   rendering together (mean-pooled, in-batch negatives).
4. Saves the weights in float16 with config.json, tokenizer.json and MODEL_CARD.md.

The requests of labs/data/ are not used, so the labs' test sets stay unseen.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
from transformers import BertConfig, BertForMaskedLM

LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))
import nlp_utils as U  # noqa: E402
import prepare_data as G  # noqa: E402

SEED = 4242
VOCAB = 4000
STEPS = 1500
BATCH = 64
MAXLEN = 48
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def corpus(n_incidents: int = 9000):
    rng = random.Random(SEED)
    texts, pairs = [], []
    for i in range(n_incidents):
        inc = G.Incident(rng, i + 1)
        rendered = {}
        for v in ("en", "msa"):
            sub = random.Random(SEED * 7 + i)
            text, _ = G.render(sub, inc, v, f"CF-{rng.randint(1000, 99999):06d}", hint=(i % 3 == 0))
            if v != "en":
                text, _ = G.arabic_noise(rng, text, [])
            rendered[v] = U.normalise(text)
        pairs.append((rendered["en"], rendered["msa"]))
        texts += [rendered["en"], rendered["msa"]]
        for _ in range(rng.randint(0, 2)):  # extra unpaired renderings
            v = rng.choice(["en", "msa"])
            text, _ = G.render(rng, inc, v, f"CF-{rng.randint(1000, 99999):06d}", hint=rng.random() < 0.3)
            texts.append(U.normalise(G.arabic_noise(rng, text, [])[0] if v != "en" else text))
    return texts, pairs


def train_bpe(texts, vocab):
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Whitespace(), pre_tokenizers.Digits(individual_digits=False)])
    trainer = trainers.BpeTrainer(vocab_size=vocab, min_frequency=2, special_tokens=SPECIALS, show_progress=False)
    tok.train_from_iterator(texts, trainer)
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))])
    tok.enable_truncation(MAXLEN)
    return tok


def batch_ids(tok, texts):
    enc = tok.encode_batch(texts)
    width = max(len(e.ids) for e in enc)
    ids = torch.zeros(len(enc), width, dtype=torch.long)
    att = torch.zeros(len(enc), width, dtype=torch.long)
    for i, e in enumerate(enc):
        ids[i, :len(e.ids)] = torch.tensor(e.ids)
        att[i, :len(e.ids)] = 1
    return ids, att


def mean_pool(hidden, att):
    m = att.unsqueeze(-1).float()
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    t0 = time.perf_counter()
    texts, pairs = corpus()
    print(f"corpus: {len(texts)} texts, {len(pairs)} parallel pairs")
    tok = train_bpe(texts, VOCAB)
    en_tok = train_bpe([t for t in texts if t.isascii()], VOCAB)
    U.ENCODER_DIR.mkdir(parents=True, exist_ok=True)
    U.TOKENIZERS_DIR.mkdir(parents=True, exist_ok=True)
    tok.save(str(U.ENCODER_DIR / "tokenizer.json"))
    en_tok.save(str(U.TOKENIZERS_DIR / "en_only.json"))

    cfg = BertConfig(vocab_size=tok.get_vocab_size(), hidden_size=128, num_hidden_layers=2, num_attention_heads=4,
                     intermediate_size=256, max_position_embeddings=64, type_vocab_size=1,
                     pad_token_id=tok.token_to_id("[PAD]"))
    model = BertForMaskedLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    mask_id, pad_id = tok.token_to_id("[MASK]"), tok.token_to_id("[PAD]")
    rng = random.Random(SEED)
    log = []
    model.train()
    for step in range(1, STEPS + 1):
        # masked-token prediction on a batch of texts
        ids, att = batch_ids(tok, rng.sample(texts, BATCH))
        labels = ids.clone()
        maskable = (att == 1) & (ids > 4)
        chosen = (torch.rand(ids.shape) < 0.15) & maskable
        labels[~chosen] = -100
        inputs = ids.clone()
        inputs[chosen] = mask_id
        out = model(input_ids=inputs, attention_mask=att, labels=labels, output_hidden_states=False)
        mlm = out.loss
        # translation ranking on a batch of English and Arabic pairs
        batch = rng.sample(pairs, 32)
        e_ids, e_att = batch_ids(tok, [p[0] for p in batch])
        a_ids, a_att = batch_ids(tok, [p[1] for p in batch])
        e = F.normalize(mean_pool(model.bert(input_ids=e_ids, attention_mask=e_att).last_hidden_state, e_att), dim=-1)
        a = F.normalize(mean_pool(model.bert(input_ids=a_ids, attention_mask=a_att).last_hidden_state, a_att), dim=-1)
        sim = e @ a.T / 0.05
        target = torch.arange(len(batch))
        rank = (F.cross_entropy(sim, target) + F.cross_entropy(sim.T, target)) / 2
        loss = mlm + rank
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 1:
            log.append({"step": step, "mlm": U.r4(mlm.item()), "rank": U.r4(rank.item())})
            print(log[-1], flush=True)
    minutes = (time.perf_counter() - t0) / 60
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    model.half().save_pretrained(str(U.ENCODER_DIR), safe_serialization=True)
    (U.ENCODER_DIR / "training_log.json").write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8", newline="\n")
    card = CARD.format(params=n_params, vocab=tok.get_vocab_size(), steps=STEPS, batch=BATCH,
                       texts=len(texts), pairs=len(pairs), mlm=log[-1]["mlm"], rank=log[-1]["rank"])
    (U.ENCODER_DIR / "MODEL_CARD.md").write_text(card, encoding="utf-8", newline="\n")
    print(f"saved: {n_params} parameters; about {minutes:.0f} minutes on this machine")


CARD = """# Model card: the course encoder (dll-encoder-mini)

**What it is.** A small BERT-style encoder made for the DEV-LLM-202 labs, so that every lab runs on
a laptop processor without downloading a model. It is a teaching model, not a production model.

| Field | Value |
|---|---|
| Architecture | Encoder only: 2 layers, 4 attention heads, hidden size 128, feed-forward 256, positions up to 64 |
| Parameters | {params} (with the masked-token head, whose output layer shares the input embeddings) |
| Tokeniser | Byte-pair encoding, {vocab} entries, trained on the same corpus; `[CLS] ... [SEP]` around each text |
| Stored as | float16 weights (`model.safetensors`); the labs load them in float32 |
| Input | Text cleaned with `nlp_utils.normalise` (no diacritics or tatweel, one alef, Western digits) |
| Output | One 128-number vector per token; mean pooling gives one vector per request |
| Licence | The course's own weights, published with the course under the course repository's terms |

**Training data.** {texts} synthetic municipal requests and {pairs} English and Modern Standard Arabic
pairs, generated by `labs/prepare_data.py` with another seed (`labs/_tools/pretrain_encoder.py`).
No real text. None of the requests in `labs/data/` was used.

**Training.** {steps} steps of {batch} texts from random weights: masked-token prediction (15% of
tokens) plus a translation-ranking loss on the pairs. Final losses: masked tokens {mlm}, ranking {rank}
(`training_log.json`).

**Overlap with the lab data.** The corpus comes from the same generator and templates as the labs'
requests, including the indirect phrasings that occur only in the labs' dev and test splits (in English
and Modern Standard Arabic). The texts differ (other incidents, places and codes); the sentence patterns
do not. A score on indirect requests can therefore overstate what the encoder would do on new phrasings.

**Known limits.**
- **No Gulf dialect in training.** Do not assume Gulf-dialect requests score like Modern Standard Arabic ones: measure by variety.
- Vocabulary of one synthetic domain: words outside municipal requests split into many pieces.
- Not trained to follow instructions or to generate text.
- Unnormalised Arabic (diacritics, Arabic-Indic digits) gives different tokens than in training.

**Intended use.** Labs on tokenisation, attention, semantic search, fine-tuning and adapters in this course.
"""

if __name__ == "__main__":
    main()
