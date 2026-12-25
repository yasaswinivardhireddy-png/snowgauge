# Running on a Snowflake account

Everything in this repository was developed and tested with Snowpark's
[local testing framework](https://docs.snowflake.com/en/developer-guide/snowpark/python/testing-locally) and local models.
**It has not been run on a Snowflake account yet.** The parts that differ on an account are small and listed here.

## Setup

```bash
export SNOWGAUGE_SNOWFLAKE=1
export SNOWFLAKE_ACCOUNT=<orgname>-<account_name> SNOWFLAKE_USER=... SNOWFLAKE_ROLE=... SNOWFLAKE_WAREHOUSE=...
export SNOWFLAKE_DATABASE=TAMARACK SNOWFLAKE_SCHEMA=OPS
export SNOWFLAKE_PASSWORD=<programmatic access token>

snowgauge load                      # creates the raw tables and the marts
```

Models run inside the account through the
[Cortex REST API](https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-rest-api), which is compatible with
OpenAI's chat completions:

```bash
export SNOWGAUGE_MODELS="claude-sonnet-4-5=https://<orgname>-<account_name>.snowflakecomputing.com/api/v2/cortex/v1"
export SNOWGAUGE_API_KEY=<programmatic access token>
export SNOWGAUGE_EMBEDDINGS="bge-small-en-v1.5=http://127.0.0.1:8081/v1"   # still a local model, see below

snowgauge ask --model claude-sonnet-4-5 "Did we meet our on-time commitment to Kestrel in October 2026?"
snowgauge eval --suite dev --model claude-sonnet-4-5 --out evals/results/dev/v8@claude-sonnet-4-5.1.jsonl
```

## What changes

| | Local | Account |
|---|---|---|
| Session | `Session.builder.config("local_testing", True)` | `Session.builder.configs({...})` |
| Metrics | the emulator runs the DataFrame operations | the same operations run in the warehouse |
| Fuzzy names | `JAROWINKLER_SIMILARITY` is patched with a Python version | Snowflake's own function |
| Model | llama.cpp | Cortex REST API; the request is checked against the documentation in `tests/test_models.py` |
| Document search | BM25 and embeddings in memory | the same; a Cortex Search service with `customer` and `effective_to` as filter columns would be the natural replacement |

## Least privilege

The agent needs `USAGE` on the warehouse, database and schema, `SELECT` on the tables, and the database role
`SNOWFLAKE.CORTEX_USER`. It never needs to write; only `snowgauge load` does. Give them different roles.
