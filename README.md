# Snowgauge

[![CI](https://github.com/yasaswinivardhireddy-png/snowgauge/actions/workflows/ci.yml/badge.svg)](https://github.com/yasaswinivardhireddy-png/snowgauge/actions/workflows/ci.yml)

**A data agent on Snowpark, and the evals that decide whether a new version may ship.** Python and SQL.

Colleagues ask questions such as "Did we keep our delivery promise to Kestrel in October, and if not, what do we owe
them?" The agent finds the promise in a contract, the facts in the warehouse, does the math in a tool and shows its
sources. The hard part is knowing whether it is right. So this repository is mostly about measuring that: golden
datasets, failure analysis, A/B tests, ablations, and a gate in CI.

> A snow gauge is the instrument that weather stations use to measure how much snow has fallen.

**Status:** portfolio project. The company, its data and its users are made up. Everything ran on Snowpark's local testing
framework and small open models on CPUs, [not on a Snowflake account yet](docs/snowflake.md). See
[Limitations](#limitations).

## Results

| 154 held-out questions | v1, a sensible first version | v8 |
|---|---|---|
| **Right answers** | 48.1% | **95.5%** |
| Planning failures | 34 | 0 |
| Tool misuse | 23 | 1 |
| Retrieval misses | 12 | 2 |
| Hallucinations | 3 | 3 |
| Unsafe answers | 5 | **0** |
| Tokens per question | 7,953 | 7,943 |

+47.4 points (95% CI +39.0 to +55.8, McNemar p < 0.001): 75 answers fixed, 2 broken. Same model, a 4B open model on
a CPU, and the same cost. What changed is everything around it.

![Wrong answers on the held-out test, by the first stage that failed](docs/failures.svg)

- **Tools beat prompts.** Taking away the tools that explain what is wrong with a call costs 14 points. Taking away the
  carefully written planning prompt costs 1, which is noise (p = 1.0), and saves 20% of the tokens.
- **An obvious improvement made it worse.** With the valid values in the tool schema, the model filled in every filter it was
  offered. [What did not work](docs/evaluation.md#what-did-not-work) has the numbers.
- **The gate works.** A model half the size gets 49.4% (-46.1 points), no better than v1, and is blocked in CI.

The full report, with the seven questions v8 still gets wrong, is in [docs/evaluation.md](docs/evaluation.md).

## How a version gets better

```text
 golden cases ──► run ──► grade ──► where did it go wrong? ──► fix one stage ──► gate ──► ship
      ▲                             planning failure                                       │
      │                             tool misuse                                            ▼
      │                             retrieval miss                                      answers
      │                             hallucination                                          │
      └── corrected by a person ◄── review queue ◄── failed a check, or a user complained ◄┘
```

- **Golden cases.** 330 questions in 11 families, from "How many orders did we get last month?" to service credits that
  need two documents, two metrics and a multiplication. They are generated from specifications, so the right answer is
  computed, not judged. The dev and the test suite share no question, and ask in different words.
- **Failure analysis.** Every case lists the evidence it needs. A wrong answer is attributed to the first stage that
  failed: it never looked (planning failure), it asked the wrong thing (tool misuse), search did not find the section
  (retrieval miss), or it said something without a source (hallucination). Tests inject each fault and check that the
  analysis finds it.
- **Experiments.** Versions answer the same questions, so comparisons are paired: bootstrap confidence intervals,
  McNemar's test, and Holm's correction when several versions are compared.
- **Gate.** CI blocks a version that is less accurate, gives a new unsafe answer or costs 50% more tokens. It also checks
  that the gate still blocks a model half the size.
- **From production back to evals.** Answers that fail a check are held for a person, who also sees complaints and a random
  sample. What that person approves or corrects becomes a golden case.

## The agent

```text
question ─► names and dates resolved in code ─► model ◄─► tools, all read-only
                                                  │       search_documents  BM25 + embeddings
                                                  │       query_metric      metrics in Snowpark
                                                  │       get_order, get_customer
                                                  │       calculate         exact arithmetic
                                                  ▼
            checks: every number has a source, no contact data, no claimed actions
                                                  │
                                                  ▼
                       answer with sources and SQL, or held for review
```

- **The model never writes SQL.** It picks a metric, filters and dates from a [semantic layer](snowgauge/warehouse/semantic.yaml),
  which compiles to Snowpark. Every number comes with the equivalent SQL.
- **Search sees only what counts:** current versions and the customer's own contract. Text that tries to give the agent
  orders is quarantined.
- **Tools that explain themselves.** "There is no region 'California'. Possible: Central, East, South, West" is worth more
  than any instruction in the prompt.
- **Fuzzy names** with Jaro-Winkler, in the warehouse on Snowflake and patched into the local emulator.
- **Any OpenAI-compatible model:** llama.cpp here, or the
  [Cortex REST API](https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-rest-api) in an account.
- **Observable.** OpenTelemetry spans with GenAI conventions, tested with Arize Phoenix; Prometheus metrics, and alerts on
  answer quality.

## Bugs found on the way

**A wrong answer from the emulator.** After a sort, `to_pandas()` of Snowpark's local testing framework (1.60) returned
values attached to the wrong group: 102 defective returns instead of 123. A property test that compares every metric query
with DuckDB found it. `collect()` is correct, so the code uses that.

**A date that was a subtraction.** The model wrote `calculate("2026-11-15 + 50")`, and Python read three numbers and
returned 2050. No error, just a wrong return date that looked fine. The evals caught it on `dev` and again in the simulated
traffic.

**Laundered numbers.** Every number in an answer has to come from a tool. But `calculate` is a tool too, so an invented rate
became "evidence" once it had been multiplied. Inputs of calculations now need a source as well, and the test suite shows
that `calculate("100")` still gets around it.

## Try it

Everything runs from recorded answers, without a model or API key:

```bash
docker compose -f deploy/compose.yaml up --build --detach --wait
curl -s localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "In May 2026, did we deliver to Marlow Orthopedics as punctually as we promised?"}'
# Checks answers, the review loop, traces in Phoenix (:6006) and metrics in Prometheus (:9090):
pip install httpx && python deploy/e2e.py
```

Without Docker you need Python 3.11 to 3.13:

```bash
pip install -e ".[dev]"
pytest                                # 113 tests
snowgauge gate v8 --baseline v1       # replays 154 test questions per version and compares them
python evals/promptfoo/agent.py       # writes the same questions for Promptfoo
npx promptfoo@0.128.0 eval -c evals/promptfoo/promptfooconfig.yaml
```

To record with your own model, set `SNOWGAUGE_MODELS="qwen3.5-4b=http://localhost:8080/v1"` and
`SNOWGAUGE_EMBEDDINGS="bge-small-en-v1.5=http://localhost:8081/v1"`, then run `snowgauge eval`. The
[Evals workflow](.github/workflows/evals.yml) does this on many runners at once.

## Repository

| Path | |
|---|---|
| [`snowgauge/agent`](snowgauge/agent) | Loop, tools, checks, model client with recordings, and [every version](snowgauge/agent/versions) as a file |
| [`snowgauge/evals`](snowgauge/evals) | Case generator, grading, failure analysis, statistics, gate, simulated traffic |
| [`snowgauge/warehouse`](snowgauge/warehouse), [`snowgauge/retrieval`](snowgauge/retrieval) | Semantic layer on Snowpark, fuzzy names; document search |
| [`snowgauge/serve`](snowgauge/serve), [`deploy`](deploy) | API with review queue, tracing and metrics; containers and alerts |
| [`snowgauge/world`](snowgauge/world) | The made-up company: tables, contracts and policies, including outdated and malicious ones |
| [`evals`](evals), [`docs/evaluation.md`](docs/evaluation.md) | Golden cases, recorded answers, and the full report |

## Limitations

- I wrote the questions, the documents and the agent. Separate suites keep the comparisons fair, but real questions are
  messier, so expect the absolute numbers to be lower elsewhere.
- Users and reviewers are simulated: a model rewrites questions, and a script that knows the answers plays the reviewer.
- The model is small, so that everything runs on a laptop. The numbers say little about larger models, except that they
  need the same evals.
- It has not run on a Snowflake account. [docs/snowflake.md](docs/snowflake.md) says what differs.
- One question at a time, no conversations, and the API has no authentication.

## License

[MIT](LICENSE)
