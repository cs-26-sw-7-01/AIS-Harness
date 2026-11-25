# Question to SQL with a query-template cache

A server that answers natural-language questions about vessels (AIS data) with SQL. An LLM
writes a query plan, the plan becomes SQL, and the SQL runs against the database. Every
template that works is stored in Qdrant. A later question that resembles a stored one can
reuse its template without asking the LLM to write SQL again.

The repository also contains a benchmark that runs the pipeline on a golden set of questions
and compares variants of the pipeline ("ablations") with statistics.

This is the Python version of the backend. It is a rewrite of the Rust crates in
`cs-26-sw-7-01/project` (`crates/app`, `crates/q2sql`, `crates/query_embed`,
`crates/benchmark`) and keeps their endpoint, pipeline stages, prompts and result files. The layout is flat on purpose: each
file is one topic and can be read from top to bottom. See
[Rust module to Python file](#rust-module-to-python-file) for where everything went.

## Install

The project uses [uv](https://docs.astral.sh/uv/), which installs the right Python version and
the exact package versions in `uv.lock` for you. Install uv once, using the command for your
system ([other ways](https://docs.astral.sh/uv/getting-started/installation/)):

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then, in the repository root:

```
uv sync                     # installs Python (the version in .python-version) and the dependencies into .venv/
cp .env.example .env        # then fill it in
```

Run the commands in this README from the repository root, through `uv run`. It uses `.venv/`
without activating it, and first brings it up to date with `uv.lock`, so nothing needs
reinstalling after a pull that changed the dependencies. To type `python` or `pytest` directly
instead, activate `.venv/` like any virtual environment (`source .venv/bin/activate`, or
`.venv\Scripts\Activate.ps1` on Windows).

`.env` holds the secrets and per-machine settings, and is never committed:

- the database (`DB_*`), reached over Tailscale
- the LLM (`LLM_PROVIDER`, `LLM_API_KEY`, optionally `LLM_MODEL`)
- Jev (`TYPESAFE_API_KEY`, optionally `JEV_MODEL`)
- Qdrant (`QDRANT_URL`, `QDRANT_API_KEY`)
- the embedding service (`EMBED_URL`)

The comments in `.env.example` explain how to pick a provider and model. Settings that are
not secret live in `config.toml`, see [Configuration](#configuration).

The database must already exist with its data. This code only reads from it, over read-only
connections. `database/migrations/` is kept as a reference for how the tables and the
`vessels` view were made; nothing here runs it.

### LLM providers

All LLM calls go through `prompt_llm` in `llm.py`, which calls the provider's
OpenAI-compatible chat completions endpoint.

| `LLM_PROVIDER` | Default model | API key |
|---|---|---|
| `groq` (default) | `openai/gpt-oss-20b` | [console.groq.com/keys](https://console.groq.com/keys) |
| `gemini` | `gemini-3.5-flash-lite` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| `xai` | `grok-4.7` | [console.x.ai](https://console.x.ai) |
| `cerebras` | `gpt-oss-120b` | [cloud.cerebras.ai](https://cloud.cerebras.ai) |
| `openrouter` | `openai/gpt-oss-20b` | [openrouter.ai/keys](https://openrouter.ai/keys) |
| `claude` | see `PROVIDERS` in `llm.py` | an Anthropic API key |
| `ollama` | `gemma4:e4b` | not needed, runs locally (`ollama pull gemma4:e4b` first) |

Empty values in `.env` count as not set. To support another provider, add one line to
`PROVIDERS` in `llm.py`.

### Jev

Jev chooses among the stored templates that Qdrant found. It is
[TypeSafe's System One API](https://docs.typesafe.ai/introduction): create a key in the
[TypeSafe console](https://console.typesafe.ai/keys) and set `TYPESAFE_API_KEY`. `JEV_MODEL`
is optional and defaults to `jev-latest`.

## Run the server

```
uv run uvicorn server:app --port 8080
```

At startup the server creates the Qdrant collection if it does not exist.

```
curl -X POST localhost:8080/query -H 'Content-Type: application/json' \
     -d '{"prompt": "what is the call sign of the vessel with IMO 9380673"}'
```

The response is `{"vessels": [<rows>], "answer": "<text answer>"}`. A pipeline failure gives
status 500 with the failing stage and the error in `detail`. FastAPI serves the API
description at `/docs`.

## Run the tests

```
uv run pytest -m "not integration"        # unit tests and the analysis tests: fast, no network
uv run pytest tests/unit                  # only the unit tests: the database and the paid APIs are faked
uv run pytest benchmark/analysis/tests    # only the analysis (statistics, categories, summary)
uv run pytest tests/integration           # real database, Qdrant, LLM and Jev; needs .env
```

The integration tests cost a little money: they send three golden questions through a
benchmark run and one golden question through the HTTP endpoint. They use their own Qdrant
collection (`sql_queries_test`) and remove it afterwards.

## How a question is answered

`pipeline.run_query` runs the steps below. Every step is timed as a named stage
(`with report.stage("jev"): ...`), and every LLM call and database query is recorded under
the stage it ran in. The benchmark writes all of that into its result files.

1. **Look for a stored template.**
   - `embed_question`: the embedding service turns the question into a vector.
   - `qdrant_search`: Qdrant returns stored questions with a cosine similarity of at least
     `similarity_threshold`, at most `candidate_limit` of them.
   - `jev`: Jev decides whether one of their templates fits the question, or none. Jev is
     told to choose none when the requested result or the filters differ. How a template is
     described to Jev is set by `jev_template_detail`.
   - **Confidence gate:** Jev returns a confidence with its choice. A selection below
     `jev_min_confidence` is not reused; new SQL is generated instead.
2. **Reuse it** (path `cache_reuse`, stages `template_resolve` and `db_query`). The
   template's parameters are filled in from the new question and the SQL runs. Reused
   templates are not validated again. If the template cannot be filled in, the question
   falls through to step 3 (path `cache_fallback`).
3. **Generate new SQL** (path `generated`).
   - `plan_generation`, `plan_resolve`: the LLM writes a query plan and a corrected version
     of the question, and the plan is turned into SQL from fixed building blocks.
   - With `sql_generation = "direct"` the LLM writes the SQL itself instead of a plan
     (stages `sql_generation`, `sql_resolve`), see [Direct mode](#direct-mode).
   - `validation`: with `validate = true`, LLM calls check the SQL and the rows it returns,
     see [Validation](#validation). Otherwise the SQL just runs (`db_query`).
4. **Store the template** (`store_embed`, `store_insert`). The template that produced the
   final SQL is stored in Qdrant under the corrected question, with the specific values
   stripped out. If storing fails the user still gets the answer, and the reason is reported.
5. **Answer** (`answer`). The text answer is formatted directly from the rows, without an
   LLM call: `Found 2 matching results: name: X, MMSI: 1; ...`. This keeps the text consistent
   with the data.

### Templates and parameters

A template is a query with named parameter slots instead of specific values. Each parameter
has an `extractor`, which says what kind of value it is and how to find it in a question:

| Extractor | Value |
|---|---|
| `mmsi` | A nine-digit MMSI |
| `callsign` | The value after a "call sign" label, upper-cased |
| `imo` | Seven digits after an "IMO" label, without the prefix |
| `number` | A number next to a comparison, such as "longer than 200" or "12,5" |
| `explicit_date` | One date or moment, see [Dates and times](#dates-and-times) |
| `date_range_start`, `date_range_end` | The two ends of a period |
| `vessel_name_from_db` | A vessel name that exists in the database |
| `ship_type_from_db` | A ship type that exists in the database |
| `zone_name_from_db` | A place from the `zone` table, see [Zones](#zones) |

A template may use at most one parameter per extractor. A requested limit ("the 5 fastest")
is fixed in the template, not a parameter, so templates with different limits are different
candidates.

`resolve.resolve_parameters` fills the slots in, in one of two modes:

- **Generated mode** (a template the LLM just wrote). The LLM supplied the values together
  with the template. They are checked and normalised, and there is no second LLM call.
- **Cached mode** (a reused template). Stored values are ignored. The values are extracted
  from the new question with plain code (`parameters.py`). Vessel names, ship types and
  zones are matched against the names in the database.

**LLM fallback.** If a slot of a reused template is not found or is ambiguous, one LLM call
(`fill_missing.py`) is made for all such slots together. It gets the question, the template,
the values already resolved and at most 16 matching database candidates per slot; full
catalogs are never sent. The reply holds each value with the exact words of the question it
was taken from. Those are checked: the evidence must be in the question, a database value
must be one of the candidates, a number must equal its evidence and keep the template's
operator, and a date range must not end before it starts. The call has a 20-second timeout
and a 16,000-byte input limit. If it fails, times out or says the template does not fit, a
fresh template is generated (step 3). Database errors are returned as errors.

### Dates and times

A time is kept at the precision the question gives: a whole day (`2026-09-08`), a whole
minute (`2026-09-08T20:00`, also written "on 2026-09-08 at 20:00") or an exact timestamp
with seconds. In SQL a day or a minute becomes a range (`ts_raw >= start AND ts_raw < end`),
which lets Postgres skip the daily tables it does not need.

- A lookup of one vessel (by name, MMSI, call sign or IMO) at a minute or timestamp returns
  only the newest report in it (`ORDER BY ts_raw DESC LIMIT 1`), unless the plan sets its own
  ordering or limit. Counts and whole days are not narrowed.
- A lookup of one value of one vessel without a moment, such as "how long is WISMAR",
  returns the vessel's most common value across its reports. Placeholders (`NULL`, an empty
  string, `Unknown`, `Undefined`, `Unknown value`) rank last. A vessel sends thousands of
  reports and a few are incomplete or disagree, so the most common value is the stable answer.

### The `vessels` view

`ais_all` holds every position report. `vessels` is a materialized view with one row per
vessel: its most common known name, ship type and other static details. The lists of vessel
names and ship types that parameters are matched against come from this view, and are loaded
once and kept until the server restarts. The database holds vessel reports only (Class A and
Class B transponders).

### Zones

A question about vessels "near Esbjerg" uses a `zone` filter with the `zone_name_from_db`
extractor. The name is matched against `zone.name`, `zone.asciiname` and the comma-separated
`zone.alternatenames`. Zone rows are points, so the SQL uses `ST_DWithin` to match reports
within 10 km of the zone. Several zones can share a name; a report within 10 km of any of
them matches. The report position is written exactly like the daily tables' GiST index
expression, so the database uses that index. An unknown zone name fails resolution.

### Direct mode

With `sql_generation = "direct"` the LLM writes the SQL itself, with `{{placeholders}}` for
the parameters (`direct.py`). Parameter resolution, validation, storing and reuse work the
same as in plan mode. Because this SQL is not built from fixed blocks, it must pass a
read-only check before it runs: exactly one `SELECT` statement, only over `ais_all`,
`vessels` and `zone`, and no unsafe functions such as `pg_*`. The check parses the SQL with
`sqlglot`. The template cache holds one kind of template, so empty the Qdrant collection
when switching mode on a server.

### Validation

`validation.validate` checks newly generated SQL. One attempt:

1. An LLM splits the question into structured parts, to strip noise from it.
2. An LLM compares the SQL with the question. It may report an error but not rewrite the SQL.
3. The SQL runs.
4. An LLM judges whether the returned rows answer the question.

Any failure (a step that errors, a database error, or a "no" in step 4) adds its error to a
list and goes **back to plan generation**: the LLM writes a new plan (or new direct SQL)
with the earlier errors in its prompt, including the reasoning from step 4, and the attempt
starts again. After 3 retries it gives up with all the errors listed. The template that is
stored afterwards is the one that produced the final SQL.

## Configuration

`config.toml` in the repository root. There are no command-line arguments: everything that
can be chosen is in this file or in `.env`. Unknown or misspelled keys are rejected when the
config loads.

- `[server]`: `address`, used by `uv run server.py`. With `uv run uvicorn server:app` you pass
  `--host` and `--port` yourself.
- `[pipeline]`: the pipeline **as the server runs it**. Every key is required.

  | Key | Meaning |
  |---|---|
  | `qdrant_collection` | The Qdrant collection that holds the templates (`sql_queries`) |
  | `similarity_threshold` | Minimum Qdrant similarity for a stored question to become a Jev candidate (0-1) |
  | `candidate_limit` | Maximum number of templates sent to Jev (1-254) |
  | `jev_template_detail` | How templates are described to Jev: `"select_only"` (intent and columns) or `"full"` (also filters, parameter slots, ordering and limit) |
  | `jev_timeout_secs` | Timeout for the Jev call |
  | `jev_min_confidence` | Jev selections below this confidence (0-1) are not reused; new SQL is generated instead. 0 reuses every selection |
  | `validate` | Run LLM validation on newly generated SQL |
  | `sql_generation` | `"plan"`: the LLM writes a query plan that is built into SQL. `"direct"`: the LLM writes the SQL itself |

- `[benchmark]`: what `uv run -m benchmark.main` runs.
  command-line options.

  | Key | Meaning |
  |---|---|
  | `ablations` | The ablations to run, in this order. Each name once |
  | `limit` | Optional: only the first N golden questions, for a quick and cheap test |
  | `reference` | Optional: the ablation the analysis compares the others against (default: the first one listed) |

- `[ablations.<name>]`: variants of `[pipeline]` for the benchmark only. The server never
  reads them. Each table is `[pipeline]` with only the keys it lists changed; ablations do
  not inherit from each other. `repeats` is the one key that is not a pipeline setting: how
  many times the benchmark runs that ablation (default 1). Names may contain letters,
  digits, `_` and `-`.

  ```toml
  [ablations.no_validation]
  validate = false      # switches the validation stage off
  repeats = 10          # optional
  ```

To add a new setting, see [docs/adding-a-flag.md](docs/adding-a-flag.md).

## Benchmark

The benchmark runs the golden set (`golden_sample.json`, 110 questions with their expected
rows) through the pipeline for one or more ablations. It has two steps: `benchmark/main.py`
runs the pipeline and writes result files, and the scripts in `benchmark/analysis/` read those
files and do all the statistics and charts.

```
uv run -m benchmark.main                         # 1. run what [benchmark] in config.toml says
uv run benchmark/analysis/summarize.py <time>    # 2. compare the ablations: summary.txt
```

`<time>` is the results directory the benchmark prints when it finishes
(`benchmark/results/<time>`). The full path works too.

**Warning:** the benchmark deletes and recreates the Qdrant collection named in
`qdrant_collection` before every run, so that runs cannot reuse each other's templates.
Don't run it against a Qdrant whose templates you want to keep. It also calls the paid LLM
and Jev APIs for every question; use `limit` for a cheap first try.

### How a benchmark invocation works

- **Run order:** ablations run round-robin. Round N runs every ablation that has at least N
  repeats, and the order rotates every round, so no ablation always gets the cold start.
- **One run:** Qdrant is emptied, then the golden questions run in file order. The run file
  is saved after every question (written to a temporary file and then renamed), so a crash
  loses at most one question and never leaves a half-written file.
- **Scoring:** a question passes when its returned rows exactly equal `expected_data` in the
  golden set: same columns, values and row order. Errors count as failures. The benchmark
  records pass/fail in the run file, and the analysis reads it from there.

Time-specific golden questions use minute precision (`HH:MM`). Their expected rows come from
the newest report for the requested vessel in that minute.

### Results

Everything goes to `benchmark/results/<YYYY-MM-DD_HH-MM-SS>/`, in the same format the Rust
benchmark wrote:

| File | Contents |
|---|---|
| `manifest.json` | What was run: ablations with their resolved settings, repeats, reference, run order, question limit, git commit and dirty flag, golden-set SHA-256, LLM provider, URL and model, Jev model. No secrets |
| `<ablation>/run-NN/run-NN.json` | One run: the same provenance, Qdrant point counts before and after, plain counts, and per question the outcome, SQL, answer, returned rows, time per stage, LLM calls and tokens, database queries and cache decisions |

Rows are stored as returned up to 1,000 rows. Above that, only the distinct rows with their
counts and a SHA-256 of the full result are kept, and scoring compares through the hash.

### Analysis

The scripts only read the results, so you can run them as often as you like, also on old
results. They take the results directory as a command-line argument.

```
uv run benchmark/analysis/summarize.py <time>                      # compare the ablations
uv run benchmark/analysis/summarize.py <time> --reference no_validation
uv run benchmark/analysis/mean_runs.py <time>                      # mean/std over each ablation's runs
uv run benchmark/analysis/plot_run.py <time>/<ablation>/run-01     # charts for one run
```

**`summarize.py`** writes `summary.txt` and `summary.json`. Per ablation it shows:

| Column | Meaning |
|---|---|
| `accuracy` | Mean share of passed questions over the runs |
| `95% CI` | Student's t interval over the per-run accuracies (needs at least 2 runs) |
| `vs <reference>` | Accuracy difference from the reference in percentage points |
| `95% CI` and `p` (after `vs <reference>`) | Interval and two-sided p-value from a paired bootstrap over questions on each question's pass rate (10,000 resamples, fixed seed, so it is repeatable) |
| `errors` | Share of questions where the pipeline returned an error |
| `reuse` | Share of questions answered from a stored template |
| `mean ms`, `median ms` | Latency per question |
| `LLM calls/q`, `Jev calls/q` | Calls per question |

Below that, it shows accuracy per question category: static or time-dependent, how the
vessel is identified (MMSI, IMO, call sign, name, zone), and what data is asked for. The
categories are worked out from the question text and expected columns, so the golden set
needs no labels. Warnings at the end flag incomplete runs, missing runs and runs made with a
different golden set.

**`mean_runs.py`** gives, for every ablation, the mean, standard deviation, minimum and
maximum over its runs, and writes `runs_mean.txt` and `runs_mean.json`.

**`plot_run.py`** writes `stats.txt` and charts of where the time went in one run, next to
its run file.

## Rust module to Python file

"q2sql", "app", "query_embed" and "benchmark" are the crates under `crates/` in the Rust repository `cs-26-sw-7-01/project`.

| Rust | Python | Contents |
|---|---|---|
| `app/src/main.rs` | `server.py` | The FastAPI app and the `/query` endpoint |
| `app/src/config.rs`, `config.toml` | `config.py`, `config.toml` | Settings, ablations and `[benchmark]` |
| `app/src/lib.rs` (`run_query`, `generate_with`) | `pipeline.py` | The steps in order |
| `app/src/lib.rs` (`select_cached_template`, `describe_template`, `store`), `query_embed/*` | `cache.py` | Embedding, Qdrant search and insert, choosing a template |
| `app/src/jev.rs` | `jev.py` | The Jev client |
| `app/src/answer.rs` | `answer.py` | The text answer, formatted from the rows |
| `app/src/lib.rs` (`QueryReport`, `CacheReport`), `q2sql/src/trace.rs` | `report.py` | What a run reports back: path, cache decisions, stage times, LLM calls, database queries |
| `q2sql/src/llm/llm_config.rs`, `prompt_llm.rs` | `llm.py` | LLM providers and `prompt_llm` |
| `q2sql/src/llm/extract_parameters.rs`, part of `parameter_resolution.rs` | `fill_missing.py` | The LLM fallback for slots a reused template could not fill, and its evidence checks |
| `q2sql/src/database/db.rs`, `schema.rs` | `db.py` | Read-only queries, name catalogs, the schema text for the LLM |
| `q2sql/src/parameters.rs`, `datetime.rs` | `parameters.py` | Extracting values from a question |
| `q2sql/src/sql_generation/parameter_resolution.rs` | `resolve.py` | Filling in a template's parameters, generated and cached mode |
| `q2sql/src/sql_generation/plan.rs` | `plan.py` | The query plan model, its checks and the LLM instruction |
| `q2sql/src/sql_generation/build_sql.rs` | `build_sql.py` | Plan to SQL |
| `q2sql/src/sql_generation/direct.rs` | `direct.py` | Direct mode: SQL with placeholders and the read-only check |
| `q2sql/src/validation/*` | `validation.py` | The validation loop and its three LLM prompts |
| `benchmark/src/main.rs`, `matrix.rs`, `run.rs`, `record.rs`, `provenance.rs` | `benchmark.py` | Run order, manifest, one run, the question record, provenance |
| `benchmark/src/scoring.rs` | `scoring.py` | Golden set, stored rows, pass/fail |
| `benchmark/src/cli.rs` | `[benchmark]` in `config.toml` | Which ablations run |
| `benchmark/golden_sample.json` | `golden_sample.json` | The golden questions, byte for byte |
| `benchmark/analysis/` | `analysis/` | Statistics and charts, unchanged except for paths |
| `crates/*/tests` | `tests/unit`, `tests/integration`, `analysis/tests` | Tests |

## Dependencies

Dependencies are declared in `pyproject.toml` and pinned to exact versions in `uv.lock`; commit
both. `uv add <package>` and `uv remove <package>` change both files, and `uv lock --upgrade`
moves the pins to the newest versions. pytest and locust are in the `dev` group and matplotlib,
numpy and scipy in the `analysis` group. `uv sync` installs both groups;
`uv sync --no-default-groups` installs only what the server needs.

| Package | Why |
|---|---|
| `fastapi` | The HTTP server and its request/response models. Brings Pydantic, also used for the plan and the config |
| `uvicorn` | Runs the FastAPI app |
| `httpx` | HTTP calls to the LLM, Jev and the embedding service; FastAPI's TestClient needs it too |
| `psycopg[binary,pool]` | PostgreSQL driver with a small connection pool |
| `qdrant-client` | Stores and searches the templates |
| `sqlglot` | Parses SQL for direct mode's read-only check. Deciding by hand whether LLM-written SQL is a single harmless `SELECT` would be long and easy to get wrong; Rust used the `sqlparser` crate for the same job |
| `python-dotenv` | Reads `.env` |
| `pytest` | Tests |
| `locust` | Load tests against a running server, in `tests/load_testing/` |
| `matplotlib` | `benchmark/analysis/plot_run.py` charts |
| `numpy`, `scipy` | `benchmark/analysis/stats.py`: t interval and bootstrap |

## What was simplified or dropped, and why

| What | Why |
|---|---|
| Command-line arguments of the benchmark (`--ablation`, `--all`, `--runs`, `--limit`, `--reference`) and the `arguments` field in `manifest.json` | The same choices are made under `[benchmark]` and `repeats` in `config.toml`, and the manifest records them as `repeats`, `reference`, `question_limit` and `order`. Only the offline analysis scripts still take arguments |
| Rust plumbing: async code, `Arc`/`OnceCell` shared state, error enums, the `TemplateGenerator` and `ResolvableTemplate` traits, the task-local trace recorder | They only exist because of Rust. Plain functions, exceptions and one `ContextVar` do the same job; FastAPI runs each request in a worker thread. The two template kinds simply offer the same few methods |
| Some trace fields (`start_ms`, `prompt_chars`, `response_chars`, `acquire_ms`, a span's `ok`) | The analysis scripts do not read them. Stage, purpose, duration, rows and tokens are kept |
| The `quoted_text` extractor | Rust removed it: users should not have to put values in quotes. Text values come from the plan or from the database catalogs |
| Vessel names after cue words ("the vessel named X") | Names are matched only against the names in the database, as in Rust. A guessed name that does not exist only produced empty answers |
| The LLM-written answer and `max_answer_data_chars` | The answer is formatted from the rows (`answer.py`). It is free, fast, and cannot claim "no matches" when there are rows |
| `openapi.yaml` | It described an endpoint (`/api/query`) that never existed. FastAPI documents the real one at `/docs` |
| Database setup | The database already exists on another server and this code never changes it. The migrations are kept as a reference only |
| The Rust tests under `tests/unit/test_sql_generation` and `test_validation` | They were not wired into the test runner and used an old plan format |

A few things deliberately differ from the Rust version:

- **`qdrant_collection` is a config key.** Rust had the name `sql_queries` fixed in code.
  The value is the same, so both versions share one template cache.
- **Validation feedback includes the reasoning.** When the rows do not answer the question,
  the new plan request gets the judge's reasoning ("semantic validation failed:
  Contradiction: ..."), not only the label.
- **Safety limits.** Database connections are read-only, LLM calls time out after 120
  seconds, and the rows shown to the semantics check are capped at 20,000 characters so a
  query that returns a whole table cannot produce a huge paid prompt.
- **Result hashes.** The SHA-256 of returned rows is computed from Python's compact JSON,
  which can write a decimal number differently from Rust. Scores are unaffected; only the
  `sha256` of the same rows can differ between results written by the two versions.
