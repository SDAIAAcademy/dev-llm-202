---
course: "Applied Natural Language Processing Engineering"
code: "DEV-LLM-202"
version: "2027.1.0"
deck: "capstone"
day: 4
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/dev-llm-202/slides/capstone.html"
---

# Applied Natural Language Processing Engineering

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
