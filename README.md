# Question to SQL with a query-template cache (Python)

A server that answers natural-language questions about vessels (AIS data) with SQL. An LLM
writes a query plan, the plan becomes SQL, and the SQL runs against the database. Every plan
that works is stored in Qdrant as a template. A later question that resembles a stored one
can reuse its template without asking the LLM to write a plan again.

This is a Python rewrite of the Rust backend in `../project`, with the same endpoint, the same
pipeline stages and the same purpose. It is written to be read: every file can be read top
to bottom.

## Install

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill it in
```

`.env` holds the secrets and per-machine settings: the database (reached over Tailscale), the
LLM provider and key, the Jev key, Qdrant and the embedding service. It is never committed.
The database must already exist with its data; this code only reads from it.

## Run the server

```
uvicorn server:app --port 8080
```

```
curl -X POST localhost:8080/query -H 'Content-Type: application/json' \
     -d '{"prompt": "what is the call sign of the vessel with IMO 9380673"}'
```

The response is `{"vessels": [<rows>], "answer": "<text answer>"}`. A pipeline failure gives
status 500 with the stage and the error in `detail`. At startup the server creates the
Qdrant collection if it does not exist.

## Run the tests

```
pytest tests/unit            # fast, no network: the database and the paid APIs are faked
pytest tests/integration     # real database, Qdrant, LLM and Jev; needs .env
pytest -m "not integration"  # everything except the integration tests
```

The integration tests cost a little money: they send three golden questions and one HTTP
request through the real pipeline.

## Run the benchmark

```
python benchmark.py
```

It runs the golden set (`golden_sample.json`, 100 questions) through the pipeline once per
ablation and prints accuracy, error rate, cache reuse rate and mean latency. The details of
every question go to `results/<time>.json`. A question passes when the returned rows are
exactly its `expected_data`.

What runs is set under `[benchmark]` in `config.toml`:

```toml
[benchmark]
ablations = ["full", "no_validation"]   # which ablations, in this order
limit = 10                              # only the first 10 questions; remove the line to run all 100
```

**Warning:** the benchmark empties the Qdrant collection named in `qdrant_collection` before
every run, so that runs cannot reuse each other's templates.

## Toggle an ablation

`[pipeline]` in `config.toml` is the pipeline as the server runs it. An ablation is a named
variant of it for the benchmark: `[pipeline]` with only the listed keys changed.

```toml
[ablations.no_validation]
validate = false      # switches the validation stage off
repeats = 3           # optional: run this ablation three times (default 1)
```

To try a new variant, add a table like the one above and put its name in
`[benchmark] ablations`. To change what the server itself does, change the key in
`[pipeline]`. Unknown or misspelled keys are rejected when the config loads.

| `[pipeline]` key | Meaning |
|---|---|
| `qdrant_collection` | The Qdrant collection that holds the templates |
| `similarity_threshold` | Minimum Qdrant similarity for a stored question to become a Jev candidate (0-1) |
| `candidate_limit` | Maximum number of templates sent to Jev (1-254) |
| `jev_template_detail` | How templates are described to Jev: `"select_only"` or `"full"` |
| `jev_timeout_secs` | Timeout for the Jev call |
| `validate` | Run LLM validation on newly generated SQL |
| `max_answer_data_chars` | How much of the result the answer-writing LLM sees |

## How a question is answered

`pipeline.py` runs these stages in order. The names are the ones in the benchmark's `stage_ms`.

1. `embed_question`: the embedding service turns the question into a vector.
2. `qdrant_search`: Qdrant returns stored questions above `similarity_threshold`.
3. `jev`: Jev picks one of their templates, or none.
4. `template_resolve`, `db_query`: the template's parameters are filled in from the new
   question and the SQL runs (path `cache_reuse`). If the template cannot be filled in, the
   question continues at stage 5 (path `cache_fallback`).
5. `plan_generation`: the LLM writes a corrected question and a query plan (path `generated`).
6. `plan_resolve`: the plan is checked, its parameters are resolved, and it becomes SQL.
7. `validation`: an LLM checks the SQL, the SQL runs, and an LLM judges whether the rows
   answer the question, with up to 3 retries. With `validate = false` the SQL just runs (`db_query`).
8. `store_embed`, `store_insert`: the plan is stored as a template, unless validation changed the SQL.
9. `answer`: an LLM writes 1-3 sentences from the rows.

## Rust module to Python file

| Rust | Python | Contents |
|---|---|---|
| `app/src/main.rs`, `server.rs` | `server.py` | The FastAPI app and the `/query` endpoint |
| `app/src/config.rs` | `config.py`, `config.toml` | Settings and ablations |
| `app/src/lib.rs`, `generate.rs`, `answer.rs` | `pipeline.py` | `run_query`: the stages in order |
| `app/src/report.rs`, `q2sql/src/trace.rs` | `report.py` | What a run reports back, and the stage timer |
| `app/src/cache.rs`, `query_embed/*` | `cache.py` | Embedding, Qdrant search and insert, choosing a template |
| `app/src/jev.rs` | `jev.py` | The Jev client |
| `q2sql/src/llm/*` | `llm.py` | LLM providers and `prompt_llm` |
| `q2sql/src/database/*` | `db.py` | Database queries and the schema description |
| `q2sql/src/sql_generation/plan/{mod,types,prompt}.rs` | `plan.py` | The query plan model and the LLM instruction |
| `q2sql/src/sql_generation/plan/resolve.rs` | `resolve.py` | Checking a plan and filling in its parameters |
| `q2sql/src/parameters/*` | `parameters.py` | Extracting values from a question |
| `q2sql/src/sql_generation/build_sql.rs` | `build_sql.py` | Plan to SQL |
| `q2sql/src/validation/*` | `validation.py` | The validation loop and its three LLM prompts |
| `benchmark/src/*`, `golden_sample.json` | `benchmark.py`, `golden_sample.json` | The golden set and the benchmark |
| `crates/*/tests` | `tests/unit`, `tests/integration` | Tests |

## Dependencies

| Package | Why |
|---|---|
| `fastapi` | The HTTP server and request/response models (brings Pydantic, also used for the plan and config) |
| `uvicorn` | Runs the FastAPI app |
| `httpx` | HTTP calls to the LLM, Jev and the embedding service; FastAPI's TestClient needs it too |
| `psycopg[binary,pool]` | PostgreSQL driver with a small connection pool |
| `qdrant-client` | Stores and searches the templates |
| `python-dotenv` | Reads `.env` |
| `pytest` | Tests |

## What was simplified or dropped, and why

| What | Why |
|---|---|
| Command-line arguments (`--ablation`, `--all`, `--runs`, `--limit`, `--reference`) | Not needed: the same choices are made under `[benchmark]` and `repeats` in `config.toml` |
| Database setup | The database already exists on another server. The connections are read-only |
| Async code, shared-state wrappers, error enums, trait and lifetime boilerplate | They only exist because of Rust. Plain functions and exceptions do the same job; FastAPI runs each request in a worker thread |
| Per-call tracing of every LLM call and database query | Only the time per stage is kept, in `QueryReport.stage_ms`. That is what the benchmark reports |
| Benchmark manifest, git provenance, rotating run order, compact storage of large results | Bookkeeping for long benchmark campaigns. One results file per invocation is enough to start with |
| Analysis scripts (bootstrap statistics, per-category breakdowns, charts) | Left out on purpose. They can be added later on top of `results/<time>.json` |
| The stub `recalculate_sql_query` in validation, the unused `parse_plan` and Qdrant info call | They did nothing |
| Confidence and probability checks on Jev's answer | They were only logged, never used for a decision |
| `openapi.yaml` | It described an endpoint (`/api/query`) the Rust code never had. FastAPI documents the real one at `/docs` |

Four things deliberately behave a little differently from the Rust version:

- **Own Qdrant collection.** Templates go to `sql_queries_py`, so this version and its
  benchmark never touch the Rust version's `sql_queries`.
- **Dates with "at".** `2026-09-08 at 23:01:44` is read as one timestamp. The Rust extractor
  only saw the date, so a reused template compared whole days.
- **Numbers written as text.** When the LLM writes an MMSI as `"245319000"` instead of
  `245319000`, it is accepted. Rust rejected the plan.
- **Prompts.** The plan and validation prompts are copied word for word. The answer prompt
  got one extra sentence, because the LLM often claimed "no matching vessels" when the rows
  did not repeat the vessel's name. The rows shown to the semantics check are capped at
  20,000 characters, so a query that returns the whole table cannot produce a huge paid prompt.
