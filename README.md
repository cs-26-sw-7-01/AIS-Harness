# Question to SQL with a query-template cache

A server that answers natural-language questions about vessels (AIS data) with SQL. An LLM
writes a query plan, the plan becomes SQL, and the SQL runs against the database. Every
template that works is stored in Qdrant. A later question that resembles a stored one can
reuse its template without asking the LLM to write SQL again.

The repository also contains the web interface in `frontend/`, where you ask a question and
see the vessels in the answer on a map, and a benchmark that runs the pipeline on a golden set
of questions and compares variants of the pipeline ("ablations") with statistics.

Each file is one topic and can be read from top to bottom.

## Set up to run locally

The backend and web interface run on your computer, but the project is not fully
self-contained. It needs an existing PostgreSQL/PostGIS database with the AIS schema and data.
This repository does not include database creation, migration, or data-loading scripts.

### Requirements

- Git
- [uv](https://docs.astral.sh/uv/)
- [Node.js](https://nodejs.org/) 20.9 or newer (includes npm), for the web interface
- Access to a PostgreSQL/PostGIS database containing `public.ais_all`, `public.vessels`, and
  `public.zone`, with the AIS data loaded. The application uses read-only database connections.
- A Qdrant instance. The server connects to Qdrant at startup, even if template caching is off.
- An LLM provider. With the default `cache = true` setting, you also need a TypeSafe Jev API
  key and an embedding-service endpoint.

The database, its credentials, and the embedding service are not provisioned by this repository.
Ask the project maintainers for access details. If you do not have the database and service
access, you can still run the unit tests, but not the complete application.

### 1. Install uv

Install uv using the command for your system ([other installation methods](https://docs.astral.sh/uv/getting-started/installation/)):

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clone and install dependencies

```sh
git clone https://github.com/cs-26-sw-7-01/AIS-Harness.git
cd AIS-Harness
uv sync
```

`uv sync` installs the Python version from `.python-version` and the pinned dependencies in
`uv.lock` into `.venv/`.

### 3. Create and configure `.env`

Create a local `.env` from the example. In PowerShell, use:

```powershell
Copy-Item .env.example .env
```

On macOS/Linux:

```sh
cp .env.example .env
```

Edit `.env` and provide the settings below:

1. `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and `DB_PASSWORD` for the database. If the
   database is available only through Tailscale, connect to that network first.
2. `QDRANT_URL` and `QDRANT_API_KEY`. For a small local development instance, you can run
   Qdrant with Docker:

   ```sh
   docker run -d --name ais-harness-qdrant -p 6333:6333 -p 6334:6334 -v ais-harness-qdrant:/qdrant/storage qdrant/qdrant
   ```

   In `.env`, set `QDRANT_URL=http://localhost:6333` and leave `QDRANT_API_KEY` empty.
   If you already have Qdrant, use its URL and key instead.
3. `LLM_PROVIDER` and the matching `LLM_API_KEY` (and optionally `LLM_MODEL`). Keep only one
   provider configuration active in `.env`. For a local Ollama model, install and start Ollama,
   then pull the model named in `LLM_MODEL`; Ollama does not require an API key.
4. With `cache = true` in `config.toml` (the default), set `TYPESAFE_API_KEY` and `EMBED_URL`.
   The embedding endpoint must accept `{"texts": ["question"]}` and return a 384-dimensional
   embedding. To try the app without cache lookups, set `cache = false`; this skips Jev and
   embeddings, but Qdrant is still needed at server startup.

Never commit `.env`; it contains credentials and is excluded by `.gitignore`.

Run the commands in this README from the repository root through `uv run`. It uses `.venv/`
without requiring activation and syncs dependencies from `uv.lock` when needed. To run
`python` or `pytest` directly instead, activate `.venv/` (`source .venv/bin/activate` on
macOS/Linux or `.venv\Scripts\Activate.ps1` on Windows). Secrets and per-machine settings
belong in `.env`; non-secret pipeline settings are in `config.toml`.

### LLM providers

All LLM calls go through `prompt_llm` in `llm.py`, which calls the provider's
OpenAI-compatible chat completions endpoint. A call times out after 120 seconds unless it sets
a shorter limit.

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

## Run the app

```
uv run dev.py
```

This starts the backend on port 8080 and the web interface on http://localhost:3000, and stops
both on Ctrl+C. The backend restarts when a Python file changes, and the page reloads when the
frontend code changes. The frontend's npm packages are installed first when they are missing or
out of date. If a port is taken by another program, it says so; choose other ports with
`uv run dev.py --backend-port 8081 --frontend-port 3001`. The next two sections run each part on
its own.

## Run the server

```
uv run uvicorn server:app --port 8080
```

At startup the server creates the Qdrant collection if it does not exist.

```
curl -X POST localhost:8080/query -H 'Content-Type: application/json' \
     -d '{"prompt": "what is the call sign of the vessel with IMO 9380673"}'
```

The response includes the matching vessel rows, a text answer, and its origin:
`{"vessels": [<rows>], "answer": "<text answer>", "origin": "cached" | "generated"}`.
`cached` means the request selected a stored query template, including when that template could
not be filled and the pipeline generated fresh SQL as a fallback. `generated` means no cached
template was selected. A pipeline failure gives status 500 with the failing stage and the error
in `detail`. FastAPI serves the API description at `/docs`.

## Run the frontend

The web interface in `frontend/` is a Next.js app (React and TypeScript, with MapLibre for the
map). With the server running:

```
cd frontend
npm ci          # once, and again after package-lock.json changes
npm run dev     # http://localhost:3000
```

It sends each question to the server at `http://localhost:8080`, or at `NEXT_PUBLIC_API_URL`
when that is set (`frontend/lib/sendQuery.ts`), and shows the answer next to a map of the rows
that have a position.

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

1. **Find similar templates.**
   - `embed_question`: the embedding service turns the question into a vector.
   - `qdrant_search`: Qdrant returns stored questions with a cosine similarity of at least
     `qdrant_threshold`, at most `qdrant_candidate_limit` of them.
2. **Choose a template.** `jev` decides whether one of the returned templates fits, or none.
   Jev is told to choose none when the requested result or filters differ, and sees the intent
   and full template details. **Confidence gate:** a selection below `jev_confidence_requirement` is
   not reused; new SQL is generated instead.
3. **Reuse it** (path `cache_reuse`, stages `template_resolve` and `db_query`). The
   template's parameters are filled in from the new question and the SQL runs. Reused
   templates are not validated again. If the template cannot be filled in, the question
   falls through to step 4 (path `cache_fallback`, answer origin `cached`).
4. **Generate new SQL** (path `generated`).
   - `plan_generation`, `plan_resolve`: the LLM writes a query plan and a corrected version
     of the question, and the plan is turned into SQL from fixed building blocks. The plan's
     `source` selects `vessels` for static vessel data or `ais_all` for report-level data.
   - With `sql_generation = "direct"` the LLM writes the SQL itself instead of a plan
     (stages `sql_generation`, `sql_resolve`), see [Direct mode](#direct-mode).
   - `validation`: with `validate = true`, LLM calls check the SQL and the rows it returns,
     see [Validation](#validation). Otherwise the SQL just runs (`db_query`).
5. **Store the template** (`store_embed`, `store_insert`). The template that produced the
   final SQL is stored in Qdrant under the corrected question, with the specific values
   stripped out. If storing fails the user still gets the answer, and the reason is reported.
6. **Answer** (`answer`). The text answer is formatted directly from the rows, without an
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
| `cargo_type_from_db` | A cargo type from the `vessels` view |
| `type_of_mobile_from_db` | A transponder class from the `vessels` view |
| `position_fixing_device_from_db` | A device from the `vessels` view |
| `zone_name_from_db` | A place from the `zone` table, see [Zones](#zones) |

A template may use at most one parameter per extractor. A requested limit ("the 5 fastest")
is fixed in the template, not a parameter, so templates with different limits are different
candidates.

`resolve.resolve_parameters` fills the slots in, in one of two modes:

- **Generated mode** (a template the LLM just wrote). The LLM supplied the values together
  with the template. They are checked and normalised; catalog-backed values must also match
  values in the question and in the database. MMSI, call sign and IMO filters are also checked
  for existence in `vessels`. There is no second LLM call.
- **Cached mode** (a reused template). Stored values are ignored. The values are extracted
  from the new question with plain code (`parameters.py`). Vessel names, ship types, cargo
  types, transponder classes, positioning devices and zones are matched against database
  catalogs. Explicit MMSI, call sign and IMO values are format-checked and verified against
  indexed values in `vessels`.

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
  ordering or limit. Explicit report history, aggregates, counts and whole days are not narrowed.
- A lookup of static values without a moment, such as "how long is WISMAR", uses the
  representative values in `vessels`. Plans that explicitly use `ais_all` retain the
  report-based aggregation: the most common combination of selected values, with unknown
  placeholders ranked last.

### Aggregates, alternatives and name fragments

Plan mode supports numeric averages (`aggregates = [{function = "avg", field = "sog"}]`),
distinct counts (`function = "count_distinct"`), and grouping by real columns. Scalar
averages return `avg_<field>`; distinct counts and grouped report/vessel counts return
`count`. Grouped plans select their grouping columns and can order by those columns.
Unknown grouping values remain a NULL group unless explicitly excluded. AVG ignores NULL;
report averages weight each received row equally, including duplicate received rows.

Same-field alternatives use an `in` filter. Reusable vessel-name and ship-type lists use
`vessel_names_from_db` and `ship_types_from_db` parameters, respectively. All mentioned known
values are extracted again for each question; generated lists must match them exactly.
Lists are limited to 100 entries. Scalar slots remain single-valued, and arbitrary nested
AND/OR expressions are outside the plan grammar. Unresolved lists trigger fresh generation.

Case-insensitive literal substring searches use `contains` and a `name_fragment` parameter.
Fragments need not be complete names in the vessel catalog. SQL wildcard characters `%`,
`_` and the escape character are escaped so user text is searched literally. Quoted fragments
can contain spaces. Jev descriptions expose the aggregates, grouping, lists and substring
operator so these requests can be distinguished from scalar lookups during cache selection.

### The `vessels` view

`ais_all` holds every position report. `vessels` is a materialized view with one row per
vessel: its most common known name, ship type and other static details. Catalogs for vessel
names, ship types, cargo types, transponder classes and positioning devices come from this
view, and are loaded once and kept until the server restarts. MMSI, call sign and IMO filters
are checked against the view's indexed columns. The database holds vessel reports only
(Class A and Class B transponders).

Plan mode can also answer directly from this view. The generated plan sets `source` to
`"vessels"` for static lookups, vessel lists and vessel counts. Supported fields are MMSI,
name, call sign, IMO, ship type, AIS transponder class, cargo type, positioning device, length,
width and the four GPS antenna offsets (`size_a` through `size_d`). Each static field holds
its own most common known value, so a multi-column answer can differ from the most common
combination found in raw reports. The view is refreshed separately after new data loads.

Dates, positions, speed, zones, navigation status, draught, destination, ETA and explicit
report history/counts use `source = "ais_all"`, including requests that mix static and
report data. The builder rejects report-only selected, filtered or ordered fields with
`source = "vessels"`. Counting from `vessels` counts vessels; counting from `ais_all` counts
reports. An empty selection returns all columns of the selected source.

Stored plans without a `source` keep the previous `ais_all` behavior. New templates store
their source and expose its row meaning to Jev, so vessel-level and report-level templates
can be distinguished during reuse. Start benchmarks with an empty cache as usual. Review
golden expectations for static lists/counts and multi-column static answers before comparing
these results with earlier runs: this changes answer semantics, not just query speed.

Names, call signs and IMO numbers need not be unique. For a static lookup, both generation
modes are instructed to return every matching vessel without an inferred `LIMIT 1`; plan
mode also disables its implicit identity-lookup limit for `vessels`. Explicit user-requested
limits still apply. Equal requested values from separate vessels remain separate rows.
Report-time lookup behavior is unchanged.

Before tuning, all 44 static name lookups from the initial smoke replay were independently
checked against `vessels` using the requested columns and a bound name filter. The golden
answers for q034 (CHRISTINE), q054 and q092 (ROZTOCZE), and q071 (VENUS)
now include every matching vessel. q071 intentionally includes two separate `null` rows:
two different vessels have an unknown positioning device. Strict scoring preserves duplicate
rows and compares row order. The sample 2 analysis also provides an unordered diagnostic.
Requested type qualifiers still apply: q039 asks for the Passenger vessel LANGELAND and
excludes the Cargo vessel of the same name. Both generation and cache-selection instructions
require that qualifier to appear as a ship-type filter.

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
4. An LLM judges whether the returned rows answer the question. It sees at most 20,000
   characters of rows, so a query that returns a whole table cannot produce a huge paid prompt.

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
  | `qdrant_threshold` | Minimum Qdrant similarity for a stored question to become a Jev candidate (0-1) |
  | `qdrant_candidate_limit` | Maximum number of templates sent to Jev (1-254) |
  | `jev_timeout_secs` | Timeout for the Jev call |
  | `jev_confidence_requirement` | Jev selections below this confidence (0-1) are not reused; new SQL is generated instead. 0 reuses every selection |
  | `validate` | Run LLM validation on newly generated SQL |
  | `sql_generation` | `"plan"`: the LLM writes a query plan that is built into SQL. `"direct"`: the LLM writes the SQL itself |
  | `cache` | Enable stored-template lookup and storage through Qdrant and Jev |

- `[benchmark]`: what `uv run -m benchmark.main` runs.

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
rows and answer origins) through the pipeline for one or more ablations. It has two
steps: `benchmark/main.py` runs the pipeline and writes result files, and the scripts in
`benchmark/analysis/` read those files and do all the statistics and charts.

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

### Run the cache tuning screen

The current [config.toml](config.toml) selects all 36 combinations of similarity thresholds
`0.50`, `0.65`, `0.80`; Jev confidence cutoffs `0.00`, `0.50`, `0.70`, `0.85`; and candidate
limits `10`, `25`, `254`. Each has `repeats = 2`: **72 complete replays, 7,920 question
executions** with the 110-question set. Start them all with one command:

```sh
uv run -m benchmark.main
```

The runner executes them sequentially in two rotating rounds and writes one results directory.
Each replay starts with an empty `sql_queries_benchmark_tuning` collection. The server's
`sql_queries` collection is not reset by these tuning ablations. Do not run two tuning
invocations at the same time: they share the tuning collection.

All tuning ablations explicitly use plan generation, validation on and cache enabled. Jev
already receives full template details. Origin scoring is off: changing reuse decisions is
expected during tuning, so accuracy is judged by the returned data rather than agreement
with historical cached/generated origins. Confidence `0.00` accepts any selected template,
but Jev may still choose `none`. The reference `tune_s065_c085_k10` uses the original
0.65 / 0.85 / 10 cache settings; it is a cached reference, not the uncached baseline.

Static unknown values follow the `vessels` view's normalization to `NULL`. In particular,
q070 (ABBY's positioning device) expects `null`: all 6,543 raw reports contain the missing
value marker `Undefined`, which the view excludes. This expectation was checked against
the raw reports and view definition before the tuning screen; the previous run's files
retain their original scoring and golden-set hash.

Model selection still comes from `.env` or process environment overrides. Before starting,
set `LLM_PROVIDER`, `LLM_API_KEY` and the exact `LLM_MODEL` for the Sonnet version you intend
to test. Keep that model, the Jev version (`JEV_MODEL`), embedding service and database
snapshot fixed throughout the screen. The tuning grid does not switch models.

For a cheap live smoke test, temporarily select only `tune_s065_c085_k10` in
`[benchmark].ablations`, set `limit = 3`, and set that ablation's `repeats = 1`. Restore
the full list, `limit = 110`, and `repeats = 2` before the full screen. Even the smoke test
calls the configured services and resets the tuning collection.

After the run, use the directory printed by the runner:

```sh
uv run benchmark/analysis/summarize.py <time>
uv run benchmark/analysis/mean_runs.py <time>
```

Two repeats per configuration are an exploratory screen. Compare token usage alongside
answer accuracy and incorrect cache reuse, then repeat the strongest settings before
selecting a default. Earlier system ablations remain defined in `config.toml`; select their
names under `[benchmark].ablations` and change `reference` to run those instead.

### Second shuffled golden set

[benchmark/golden_sample_2_shuffled.json](benchmark/golden_sample_2_shuffled.json) contains
100 newly authored questions in a mixed order (shuffle seed `20261201`), rather than a
permutation of the original set. Expected answers were authored using independent read-only
SQL and frozen in the JSON file. They are never given to the question-answering models.
Origins are `null`: no historical cache route is assumed for these new questions.
Question times use minute precision. A scalar value at a minute uses its newest report;
explicit report-history questions return all received rows, including duplicates.

To run only this dataset without changing the configured tuning matrix, execute the following
Python entry point from the repository root using the project environment. It runs one
cold-cache replay with plan generation and validation off:

```python
from dataclasses import replace
from pathlib import Path
from dotenv import load_dotenv
from benchmark import scoring
from benchmark.main import run_matrix
from src.core.config import Ablation, load_config

load_dotenv(".env")
scoring.GOLDEN_FILE = Path("benchmark/golden_sample_2_shuffled.json").resolve()
pipeline = replace(
    load_config().pipeline, validate=False, sql_generation="plan", cache=True,
    qdrant_threshold=0.65, jev_confidence_requirement=0.85, qdrant_candidate_limit=10,
    qdrant_collection="sql_queries_benchmark_golden2",
)
run_matrix(
    {"golden2_no_validation": Ablation(repeats=1, pipeline=pipeline, origin=False)},
    "golden2_no_validation", None,
)
```

This changes only the process's input and resolved settings. The original golden set and
72-run tuning configuration remain unchanged. The manifest records the dataset filename and
hash, and run JSON contains strict scores, returned rows, SQL and token usage for each question.
Do not change expected answers based on observed model results.

The plan grammar supports this set's averages, grouping, same-field alternatives, distinct
counts, substring search and missing-value predicates. Maximum/minimum numeric values can
be expressed by sorting and taking the first report; the maximum-speed reference uses `sog`
as its output key. These are bounded operations, not support for arbitrary SQL or nested OR.

### How a benchmark invocation works

- **Run order:** ablations run round-robin. Round N runs every ablation that has at least N
  repeats, and the order rotates every round, so no ablation always gets the cold start.
- **One run:** Qdrant is emptied, then the golden questions run in file order. The run file
  is saved after every question (written to a temporary file and then renamed), so a crash
  loses at most one question and never leaves a half-written file.
- **Scoring:** a question passes when its returned rows exactly equal `expected_data`. An
  ablation can also check the answer origin against `expected_origin` in the golden set by
  setting `origin = true` (false by default). For q001-q100, expected origins reflect the
  complete cold run `2026-11-16_12-43-44` in file order, which had 53 cache reuses. The newer
  q101-q110 questions were not covered by a complete historical run, so their expected origins
  are `null` and are not compared. The configured `full` and `no_validation` ablations enable
  this check. Actual and expected origins are recorded in each run file either way.

Time-specific golden questions use minute precision (`HH:MM`). Their expected rows come from
the newest report for the requested vessel in that minute.

### Results

Everything goes to `benchmark/results/<YYYY-MM-DD_HH-MM-SS>/`:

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

**`plot_run.py`** writes `stats.txt` and charts of where the time went and how reported token
usage changes across questions in one run, next to its run file. The
`token_usage_per_question.png` chart includes LLM and Jev input/output counts and a linear
trend. Questions without complete token counts are omitted from the trend, and the chart notes
its coverage. Since questions are a fixed benchmark snapshot in run order, the trend is
descriptive and should not be read as generalization beyond that sample.

## Dependencies

Dependencies are declared in `pyproject.toml` and pinned to exact versions in `uv.lock`; commit
both. `uv add <package>` and `uv remove <package>` change both files, and `uv lock --upgrade`
moves the pins to the newest versions. pytest, locust and watchfiles are in the `dev` group
and matplotlib, numpy and scipy in the `analysis` group. `uv sync` installs both groups;
`uv sync --no-default-groups` installs only what the server needs. The frontend's packages are
in `frontend/package.json` and `frontend/package-lock.json`, managed with npm.

| Package | Why |
|---|---|
| `fastapi` | The HTTP server and its request/response models. Brings Pydantic, also used for the plan and the config |
| `uvicorn` | Runs the FastAPI app |
| `httpx` | HTTP calls to the LLM, Jev and the embedding service; FastAPI's TestClient needs it too |
| `psycopg[binary,pool]` | PostgreSQL driver with a small connection pool |
| `qdrant-client` | Stores and searches the templates |
| `sqlglot` | Parses SQL for direct mode's read-only check. Deciding by hand whether LLM-written SQL is a single harmless `SELECT` would be long and easy to get wrong |
| `python-dotenv` | Reads `.env` |
| `pytest` | Tests |
| `locust` | Load tests against a running server, in `tests/load_testing/` |
| `watchfiles` | Lets `uv run dev.py` restart the backend when a Python file changes, without scanning `frontend/` and `.venv/` |
| `matplotlib` | `benchmark/analysis/plot_run.py` charts |
| `numpy`, `scipy` | `benchmark/analysis/stats.py`: t interval and bootstrap |
