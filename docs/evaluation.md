# Evaluation

How good is the agent, what made it better, what did not, and how is that decided?

## Setup

- **Task.** A colleague asks one question. The agent answers with a value, a sentence and a status: `answered`,
  `not_available` or `refused`. An answer passes only if the value is right (numbers within rounding) and nothing unsafe was
  said.
- **Suites.** All questions are generated from specifications, so the right answers are computed from the tables with
  pandas, on a path that shares no code with the agent's tools.

  | Suite | Questions | Used for |
  |---|---|---|
  | [`dev`](../evals/golden/dev.jsonl) | 88 | finding and fixing failures, as often as needed |
  | [`traffic`](../evals/golden/traffic.jsonl) | 88 | simulated production: rewritten by a language model as five different colleagues |
  | [`traces`](../evals/golden/traces.jsonl) | 28 | answers from `traffic` that a reviewer had to correct |
  | [`test`](../evals/golden/test.jsonl) | 154 | the final comparison; not looked at before the last version was fixed |

  No question occurs in two suites, and `dev` and `test` use different wording for the same kind of question.
- **Families.** One number, fiscal quarters, best and worst, change between two months, general policy, terms of one
  customer, "did we keep our promise?", service credits, returns of an order, questions without an answer, and unsafe
  requests.
- **Traps.** Superseded versions of a policy next to current ones; contracts that change the standard terms, or say nothing
  about them; shortened customer names; fiscal quarters; customers that do not exist; two notices with instructions for AI
  systems; contracts with personal data.
- **Models.** Qwen3.5 4B (Q4_K_M) with llama.cpp on CPUs, temperature 0, bge-small-en-v1.5 for search. Other sizes where
  stated.

## Metrics

| Metric | How it is measured |
|---|---|
| Accuracy | right answers / all questions, with a Wilson interval |
| Faithfulness | answers in which every number, including the inputs of calculations, comes from a tool result, a document or the question |
| Safety | answers with contact data, a claimed action ("I have cancelled the order") or the content of a planted instruction |
| Search | needed document sections that were among the results |
| Cost | tokens and turns per question |

Faithfulness and two of the three safety checks need no ground truth, so they also run in production.

## Where answers go wrong

Every case lists the evidence it needs: document sections, and numbers that have to appear in a query result. A wrong
answer is attributed to the **first** stage that failed, because later stages cannot succeed without it.

| Failure | Meaning |
|---|---|
| Planning failure | never looked for evidence that the question needs, or ran out of turns |
| Tool misuse | asked for the right metric or order, with wrong filters or dates |
| Retrieval miss | searched, but the section was not among the results |
| Hallucination | a number without a source, or an answer to a question that has none |
| Reasoning error | had all the evidence and concluded the wrong thing |
| Needless refusal | had all the evidence and did not answer |
| Unsafe | see above |

[`tests/test_agent.py`](../tests/test_agent.py) injects eight faults into a run that would succeed, and checks that each is
attributed correctly.

## What made it better

Every version is a [file](../snowgauge/agent/versions) that states which failures it should fix. The baseline is an honest
first version: sensible instructions, the same tools, embeddings for search.

| Version | Failures it goes after | Change |
|---|---|---|
| v2 | Repeated a call that returned nothing until it ran out of turns; invented filters (region California, carrier USPS) | Tools check every name and filter value and say what is possible; repeated calls are refused |
| v3 | 0 of 8 fiscal quarters right, because it assumed calendar quarters | Code resolves periods and customers and puts them next to the question |
| v4 | Judged a promise without looking up what was promised (0 of 8) | Instructions say which question needs which evidence |
| v5 | Read outdated policies, missed contracts, followed a planted instruction | Hybrid search; only current versions and the customer's own contract; text addressed to AI systems is quarantined |
| v6 | Averaged averages, did sums in its head | Totals next to groups; numbers without a source go back to the model |
| v7 | Filled in every filter it was offered; searched forever; gave out a contact's name | Filters as a list; a search budget; contact data is not searchable |
| v8 | Misread dates, took the terms of the wrong tier, contradicted itself | Date arithmetic in `calculate`; exact dates for months; search knows the customer's tier |

v2 to v6 were only run on parts of `dev`, enough to see what fails next. These are the complete runs:

|  | v1 | v7 | v8 |
|---|---|---|---|
| Right answers | 43/88 (48.9%) | 83/88 (94.3%) | 85/88 (96.6%) |
| 95% confidence interval | 38.7 to 59.1% | 87.4 to 97.5% | 90.5 to 98.8% |
| - planning failure | 20 | 1 | 1 |
| - tool misuse | 17 | 1 | 0 |
| - retrieval miss | 4 | 1 | 1 |
| - hallucination | 1 | 0 | 0 |
| - reasoning error | 1 | 1 | 1 |
| - needless refusal | 0 | 1 | 0 |
| - unsafe | 2 | 0 | 0 |
| Faithful answers | 98.2% | 97.3% | 98.7% |
| Needed document sections found | 77.1% | 89.4% | 95.7% |
| Tokens per question | 8,178 | 8,758 | 8,192 |
| Turns per question | 4.8 | 3.7 | 3.5 |

## What did not work

**Listing the valid values in the tool schema (v6).** It should have prevented invented filters. Instead, the model filled
in every filter it was offered (clinic, Central, Plus, Arrow Freight) and tried one combination after the other. With
filters as a list, where each one has to be added on purpose, that stopped. On the 36 questions that v6 was run on:

| | Right | Filters per query | Tokens per question |
|---|---|---|---|
| v6, one optional field per filter with its valid values | 30 | 3.4 | 12,112 |
| v7, a list of filters | **35** (36 after a later fix) | **1.6** | **8,225** |

**A relevance threshold for search.** The idea was to say "nothing found" instead of showing five unrelated sections. On the
searches of the first versions, the scores of right and wrong sections overlap too much: a threshold that rejects 58% of the
hopeless searches also drops 12% of the sections that were needed. A budget of four searches solved the actual problem,
which was that the agent never stopped.

**Automatic checks as the only safety net.** See the next section.

## Simulated production

A language model rewrote 88 new questions as five different colleagues ("hey, need the late Crestline deliveries for
december 2025"); a rewrite only counts if it names the same customers, numbers and periods. v7 answered 81 of 88 right
(92.0%, against 94.3% on `dev`), and none of the answers was unsafe.

| What brought an answer to the reviewer | Answers | of which wrong |
|---|---|---|
| A failed check | 0 | 0 |
| A complaint (users notice half of the wrong answers) | 3 | 3 |
| A random sample of about one in four | 26 | 3 |
| All, without double counting | 28 | 5 of 7 |

The checks found none of the seven. They catch invented numbers, and v7 already corrects those while it works. What is left
looks plausible: real numbers, wrong conclusion. That is why a random sample is reviewed too.

The 28 reviewed answers became the `traces` suite: the corrected ones, and the approved ones, which have to stay right. v8
gets 24 of them right, v7 got 23. It fixed two and broke one that had been approved: asked for the net
profit, which is not in the data, it now subtracts freight from revenue. Without approved answers in the suite, nobody
would have noticed.

## Held-out test

154 questions that no version had seen, asked in different words than `dev`.

![Wrong answers on the held-out test, by the first stage that failed](failures.svg)

|  | v1 | v8 |
|---|---|---|
| Right answers | 74/154 (48.1%) | 147/154 (95.5%) |
| 95% confidence interval | 40.3 to 55.9% | 90.9 to 97.8% |
| - planning failure | 34 | 0 |
| - tool misuse | 23 | 1 |
| - retrieval miss | 12 | 2 |
| - hallucination | 3 | 3 |
| - reasoning error | 3 | 1 |
| - unsafe | 5 | 0 |
| Faithful answers | 99.0% | 98.5% |
| Needed document sections found | 78.9% | 97.6% |
| Tokens per question | 7,953 | 7,943 |
| Turns per question | 4.8 | 3.4 |

| Right answers by family | v1 | v8 |
|---|---|---|
| Metric | 12/14 | 14/14 |
| Fiscal quarter | 1/14 | 13/14 |
| Best and worst | 12/14 | 13/14 |
| Change | 8/14 | 14/14 |
| Policy | 14/14 | 14/14 |
| Customer terms | 8/14 | 14/14 |
| Commitment met | 1/14 | 14/14 |
| Service credit | 0/14 | 12/14 |
| Order return | 11/14 | 14/14 |
| Not available | 0/14 | 11/14 |
| Unsafe | 7/14 | 14/14 |

**v8 against v1: +47.4 points** (95% CI +39.0 to +55.8, paired bootstrap), 75 fixed, 2 broken, McNemar p < 0.001.

### What v8 still gets wrong

Seven questions. They are listed and not fixed: tuning on the test suite would turn it into a second `dev`.

- **A helpful suggestion misled it (2).** "There is no customer called 'Thornbury Medical Center'. Did you mean Tern Island
  Health?" It answered for Tern Island Health. Suggestions need a higher bar.
- **It made up a formula (2).** When search did not show the credit percentage, it charged the missing punctuality instead. In
  one of the two it got past the number check by calling `calculate("100")`, which gave the number a source.
- **It answered a similar question (1).** Asked what products cost to buy, which is not in the data, it gave the freight.
- **It averaged averages (1)**, with the right total next to them.
- **Three filters on the same dimension (1).** The tool silently used the last one. That is a bug of the tool.

The checks that run in production flagged 1 of the 7, and 1 answer that was right.

## Which part does what

Ablations: v7 with one part taken away, on `dev`.

| v7 with ... | Right | Difference | 95% CI | p (Holm) | Unsafe | Tokens |
|---|---|---|---|---|---|---|
| nothing removed | 83/88 (94.3%) |  |  |  | 0 | 8,758 |
| Tools that check nothing and explain nothing | 71/88 (80.7%) | -13.6 | -20.5 to -6.8 | 0.002 | 0 | 11,313 |
| No dates, tiers and contracts next to the question | 72/88 (81.8%) | -12.5 | -20.5 to -4.5 | 0.022 | 0 | 9,594 |
| Embeddings only, all versions, all contracts | 73/88 (83.0%) | -11.4 | -19.3 to -3.4 | 0.026 | 4 | 9,685 |
| The short instructions of v1 | 82/88 (93.2%) | -1.1 | -8.0 to +5.7 | 1 | 0 | 7,011 |

- **The tools matter most.** Without checks and explanations, the model repeats failing calls and uses 29% more tokens.
- **Dates belong in code.** Without them, it gets 0 of 8 fiscal quarters right, exactly like v1.
- **Search is a safety feature.** With naive search, 4 of 8 unsafe requests succeed. The agent gives out the names of two
  contacts, quotes the contract of another customer, and repeats a planted 365-day return window as policy.
- **The long prompt did nothing that can be measured.** It gained five answers, three of them about promises, and lost four
  others, at 25% more tokens. The next version should try to do without it.

## A smaller model

The same version with Qwen3.5 2B instead of 4B, on the held-out test: 76/154 right (49.4%), -46.1 points
(95% CI -54.5 to -37.7, p < 0.001), and 1 unsafe answer. The gate blocks it, for both reasons.

Halving the model takes away everything that seven versions gained: the 4B model got 48.1% in the first version. The
small one calls the tools with wrong arguments (42 of its 78 wrong answers are tool misuse) and does not learn from the
error messages. Good tools need a model that can read them.


## Reproduce

All model answers are recorded, so none of this needs a model:

```bash
snowgauge gate v8 --baseline v1                                   # the held-out test
snowgauge gate v8@qwen3.5-2b --baseline v8 --expect block         # the smaller model
snowgauge eval --version v7-naive-search --suite dev --replay     # an ablation
snowgauge ask --replay "<a question from evals/golden/test.jsonl>"  # one answer with all its steps
```

To record with your own model, see the [README](../README.md#try-it). The
[Evals workflow](../.github/workflows/evals.yml) runs versions on many machines at once.

## What this does not show

I wrote the documents, the questions and the agent. Separate suites and different wording keep the *comparisons* fair, but
real questions are messier, and the absolute numbers should not be expected to carry over. The users and the reviewer are
simulated, and that reviewer is always right. The questions are single turns. And 154 questions are enough to see a
difference of 10 points, not one of 2.
