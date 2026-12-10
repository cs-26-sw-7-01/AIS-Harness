# Question to SQL with a query-template cache

Answers natural-language questions about vessels (AIS data) with SQL. An LLM writes a query
plan, the plan becomes SQL, and the SQL runs against the database. Every template that works is
stored in Qdrant, so a later, similar question can reuse it without the LLM writing SQL again.

The repository also holds the web interface (a chat box next to a map), a benchmark that
compares variants of the pipeline, and a Kubernetes setup with a QoS experiment.

```mermaid
flowchart LR
    UI["Frontend<br>Next.js + map"] -- "POST /query" --> API["Backend<br>FastAPI"]
    API --> EMB["Embedding service"]
    API --> QD[("Qdrant<br>template cache")]
    API --> JEV["Jev<br>picks a template"]
    API --> LLM["LLM<br>writes and checks SQL"]
    API --> DB[("PostgreSQL<br>AIS data, read-only")]
```

**Contents:** [Quick start](#quick-start) · [Project layout](#project-layout) · [Setup](#setup) ·
[Running](#running) · [How a question is answered](#how-a-question-is-answered) ·
[Configuration](#configuration) · [Testing and evaluation](#testing-and-evaluation) ·
[Dependencies](#dependencies)

## Quick start

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
   (`curl -LsSf https://astral.sh/uv/install.sh | sh`, or on Windows
   `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`) and
   [Node.js](https://nodejs.org) 20.9 or newer.
2. In the repository root:

   ```
   uv sync                 # Python (the version in .python-version) and the packages, into .venv/
   cp .env.example .env    # then fill it in, see Setup
   uv run dev.py           # backend on port 8080, web interface on http://localhost:3000
   ```

Run every command from the repository root through `uv run`: it uses `.venv/` without activating
it, and keeps it in line with `uv.lock`. Or activate `.venv/` and leave `uv run` out.

Without the team's database and servers, run it all in Kubernetes with [local data](#local-data).

## Project layout

| Path | What |
|---|---|
| `server.py` | The HTTP server: `POST /query` |
| `src/pipeline.py` | The steps of answering a question, in order |
| `src/core/` | Config (`config.py`) and the database, LLM and Jev clients (`db.py`, `llm.py`, `jev.py`) |
| `src/caching/` | The template cache (`cache.py`) and filling in parameters (`parameters.py`, `resolve.py`, `fill_missing.py`) |
| `src/sql_generation/` | Query plan to SQL (`plan.py`, `build_sql.py`) and direct mode (`direct.py`) |
| `src/validation/` | The LLM checks of new SQL |
| `src/utils/answer.py` | The text answer, formatted from the rows |
| `config.toml` | The settings that are not secret; `.env` holds the secrets |
| `frontend/` | The web interface (Next.js) |
| `benchmark/` | The benchmark (`main.py`), golden set, scoring, the run report (`report.py`) and `analysis/` |
| `tests/` | Unit and integration tests, and the Locust load test |
| `Dockerfile`, `frontend/Dockerfile` | The container images |
| `deploy/` | The Kubernetes setup (`cluster.py`, `k8s/`), local data and AIS ingestion (`local/`), and the QoS experiment (`qos/`) |
| `dev.py` | Starts the backend and the frontend together |
| `docs/` | How to add a pipeline setting |

Each file is one topic and can be read from top to bottom.

## Setup

### `.env`

The secrets and per-machine settings, never committed. `.env.example` lists them all, with
comments on choosing an LLM and a model. Empty values count as not set.

| Settings | For |
|---|---|
| `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD` | PostgreSQL with the AIS data, reached over Tailscale |
| `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_API_URL` | The LLM, see below |
| `TYPESAFE_API_KEY`, `JEV_MODEL` | Jev, [TypeSafe's System One API](https://docs.typesafe.ai/introduction) (key in the [TypeSafe console](https://console.typesafe.ai/keys)); `JEV_MODEL` defaults to `jev-latest` |
| `QDRANT_URL`, `QDRANT_API_KEY` | Qdrant, which stores the templates |
| `EMBED_URL` | The embedding service, which turns a question into a vector |

The database must already exist with its data; this code only reads it, over read-only
connections. To run the database, Qdrant and the embedding service yourself, see
[Local data](#local-data).

### LLM

Every LLM call goes through `prompt_llm` in `src/core/llm.py`, which calls the provider's
OpenAI-compatible chat API and times out after 120 s unless the caller sets less.

| `LLM_PROVIDER` | Default model | Key |
|---|---|---|
| `groq` (default) | `openai/gpt-oss-20b` | [console.groq.com/keys](https://console.groq.com/keys) |
| `gemini` | `gemini-3.5-flash-lite` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| `xai` | `grok-4.7` | [console.x.ai](https://console.x.ai) |
| `cerebras` | `gpt-oss-120b` | [cloud.cerebras.ai](https://cloud.cerebras.ai) |
| `openrouter` | `openai/gpt-oss-20b` | [openrouter.ai/keys](https://openrouter.ai/keys) |
| `claude` | `claude-sonnet-5-5` | an Anthropic API key |
| `ollama` | `gemma4:e4b` | none; runs locally (`ollama pull <model>` first) |

`LLM_MODEL` picks another model, and `LLM_API_URL` another address with the same API, such as an
Ollama on another machine. A new provider is one line in `PROVIDERS`.

## Running

### Everything

```
uv run dev.py                                            # backend :8080, frontend http://localhost:3000
uv run dev.py --backend-port 8081 --frontend-port 3001   # when a port is taken
```

It installs the frontend's npm packages when needed, restarts the backend when a Python file
changes, reloads the page when the frontend changes, and stops both on Ctrl+C.

### Backend only

```
uv run uvicorn server:app --port 8080     # or: uv run server.py, on the address in config.toml
curl -X POST localhost:8080/query -H 'Content-Type: application/json' \
     -d '{"prompt": "what is the call sign of the vessel with IMO 9380673"}'
```

The response holds the matching vessel rows, a text answer and its origin:
`{"vessels": [<rows>], "answer": "<text>", "origin": "cached" | "generated"}`. `cached` means a
stored query template was selected, also when it could not be filled in and fresh SQL was
generated as a fallback; `generated` means no stored template was selected. A failure is status
500 with the failing stage in `detail`. The API description is at `/docs`. At startup the server
creates the Qdrant collection if it is missing. Every log line carries a request id, which the
frontend sends with its question, so a question can be followed from the browser into the server
logs.

### Frontend only

```
cd frontend && npm ci && npm run dev     # http://localhost:3000
```

A Next.js app (React, TypeScript, MapLibre). It sends questions to `http://localhost:8080`, or to
`NEXT_PUBLIC_API_URL`, and shows the answer next to a map of the rows that have a position.

### Kubernetes

A local cluster in Docker, made by [kind](https://kind.sigs.k8s.io): a control plane and two
worker nodes. Needs Docker, kind and kubectl (on macOS: `brew install kind kubectl`).

```
uv run deploy/cluster.py up                      # build the images, create the cluster, deploy
uv run deploy/cluster.py up --ollama gemma3:1b   # the same, with this computer's Ollama as the LLM
uv run deploy/cluster.py up --local              # the same, with the database and Qdrant in the cluster
uv run deploy/cluster.py ingest                  # load AIS data into that database
uv run deploy/cluster.py ui                      # Headlamp, a web UI for the cluster
uv run deploy/cluster.py status                  # the copies, and the node each one runs on
uv run deploy/cluster.py down                    # delete the cluster, and the data in it
```

The frontend is then on http://localhost:30030 and the backend on http://localhost:30080: three
backend and two frontend copies spread over the nodes (`deploy/k8s/app.yaml`), with `.env` stored
as a Secret. Kubernetes sends requests only to copies that pass their readiness check, restarts
copies that crash, and takes a copy out of rotation before it stops. To see it, delete a backend
pod in the UI and keep using the app. Headlamp has no users of its own: `ui` prints a token whose
account, through its role bindings, decides what you may do. Running `up` again rebuilds the
images and restarts the copies.

### Local data

`up --local` runs the database, Qdrant and the embedding service in the cluster instead of on the
team's servers (`deploy/k8s/local-db.yaml` and `local.yaml`), and `ingest` fills the database with AIS data:

```
ollama pull hf.co/CompendiumLabs/bge-small-en-v1.5-gguf:F16   # the embedding model
uv run deploy/cluster.py up --local                    # add --ollama gemma3:1b for a local LLM as well
uv run deploy/cluster.py ingest                        # the newest 3 days with data, 00:00-01:00 of each day
uv run deploy/cluster.py ingest --last 7               # the newest 7 days with data
uv run deploy/cluster.py ingest --from 2026-09-08 --to 2026-09-14   # those days and every day between them
uv run deploy/cluster.py ingest 2026-09-10 --hours 6   # more of one day; 24 is all of it
```

The newest days are the newest the Danish Maritime Authority has published, which is a few days
before today. Production's database holds 2026-09-08 to 2026-09-14: the app's description of the
data for the LLM (`TABLE_METADATA` in `src/core/db.py`) names those days, and the benchmark asks
about them, so load them with `--from` and `--to` to get the same answers as production.

| | With `--local` |
|---|---|
| PostgreSQL + PostGIS, Qdrant | In the cluster, on volumes. The backend connects as a user that can only read |
| Embedding service | In the cluster (`deploy/local/embedder.py`), running the team service's model, `BAAI/bge-small-en-v1.5`, on this computer's Ollama: the same vectors, so the same templates are reused |
| LLM | As in `.env`, or Ollama with `--ollama` |
| Jev | Still TypeSafe's API (`TYPESAFE_API_KEY`) |

`ingest` runs `deploy/local/ingest.py` in the cluster as a Job and shows its output:

1. **Download:** each day's zip from the [Danish Maritime Authority](http://aisdata.ais.dk) is
   unzipped while it streams, and only the hours asked for are read. Every day is checked first,
   so a day that is not published yet stops the ingestion before anything changes.
2. **Load:** the vessel reports (Class A and B) go into the day's table, `aisdk-<day>`, with the
   production tables' indexes and day bound. A day loaded again is replaced.
3. **Views:** `ais_all` and `vessels` are rebuilt over every loaded day, and `zone` is loaded from
   [GeoNames](https://www.geonames.org): every place in Denmark, as in production.
4. **Restart:** the backend copies restart, since they read the vessel and zone names once.

An hour of a day is about 700,000 reports and 250 MB, and loads in about 8 s; a week takes about
2 minutes and 1.7 GB of disk. The data survives `up` and goes with `down`. To look at
it: `kubectl --context kind-sw7 exec -it postgres-0 -- psql -U ais`.

## How a question is answered

`pipeline.run_query` runs the steps below. Every step is timed as a named stage
(`with report.stage("jev"): ...`), and every LLM call and database query is recorded under
the stage it ran in. The benchmark writes all of that into its result files.

1. **Find similar templates.**
   - `embed_question`: the embedding service turns the question into a vector.
   - `qdrant_search`: Qdrant returns stored questions with a cosine similarity of at least
     `similarity_threshold`, at most `candidate_limit` of them.
2. **Choose a template.** `jev` decides whether one of the returned templates fits, or none.
   Jev is told to choose none when the requested result or filters differ, and sees the intent
   and full template details. **Confidence gate:** a selection below `jev_min_confidence` is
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

With `sql_generation = "direct"` the LLM writes the SQL with `{{placeholders}}`
(`src/sql_generation/direct.py`); everything else works as in plan mode. The SQL must first pass a
read-only check, parsed with `sqlglot`: one `SELECT`, only over `ais_all`, `vessels` and `zone`,
and no unsafe functions such as `pg_*`. Qdrant holds one kind of template, so empty it when
switching modes.

### Validation

`src/validation/validation.py` checks new SQL: an LLM splits the question into structured parts,
an LLM compares the SQL with the question (it may object, not rewrite), the SQL runs, and an LLM
judges whether the rows answer the question (seeing at most 20,000 characters of rows). A failure
goes back to step 3 with the errors, including the judge's reasoning, in the prompt. After 3
retries it gives up and lists every error.

## Configuration

`config.toml`, with `.env` for the secrets; there are no command-line arguments. Unknown keys are
rejected when the config loads.

| Section | Holds |
|---|---|
| `[server]` | `address`, used by `uv run server.py` |
| `[pipeline]` | The pipeline as the server runs it; every key is required (below) |
| `[benchmark]` | `ablations` to run, in order; optional `limit` (only the first N questions) and `reference` (default: the first ablation) |
| `[ablations.<name>]` | A benchmark variant: `[pipeline]` with only the listed keys changed (never another ablation), plus `repeats` (default 1) |

| `[pipeline]` key | Meaning |
|---|---|
| `qdrant_collection` | The Qdrant collection with the templates |
| `similarity_threshold` | Minimum similarity (0-1) for a stored question to reach Jev |
| `candidate_limit` | Maximum number of templates sent to Jev (1-254) |
| `jev_timeout_secs` | Timeout of the Jev call |
| `jev_min_confidence` | Jev picks below this (0-1) are not reused; 0 reuses them all |
| `validate` | Validate new SQL with the LLM |
| `sql_generation` | `"plan"` or `"direct"` |
| `cache` | Look up and store templates through Qdrant and Jev; `false` is the no-cache baseline |

To add a setting, see [docs/adding-a-flag.md](docs/adding-a-flag.md).

## Testing and evaluation

### Tests

```
uv run pytest -m "not integration"    # unit and analysis tests: fast, no network
uv run pytest tests/integration       # the real database, Qdrant, LLM and Jev: needs .env, costs a little
```

The integration tests send three golden questions through a benchmark run and one through the
HTTP endpoint, in their own Qdrant collection, which they remove. With a `.env` present, a bare
`uv run pytest` runs them too.

### Load test

```
uv run locust -f tests/load_testing/locust.py --host http://localhost:8080    # UI on http://localhost:8089
```

Simulated users ask the questions in `tests/load_testing/questions.json` of a running server,
through the whole pipeline, so it calls the real LLM, Jev and services.

### QoS experiment

```
uv run deploy/qos/experiment.py                           # every family once, 60 s runs (~25 min)
uv run deploy/qos/experiment.py --suite full --repeat 3   # more scenarios, each three times (~2 h)
uv run deploy/qos/experiment.py --only load,crash         # some of the families
uv run deploy/qos/experiment.py --llm gemma4:e2b          # this computer's Ollama instead of the fake LLM
uv run deploy/qos/experiment.py --dry-run                 # only show what would run, and how long it takes
```

Runs in the Kubernetes cluster, in its own namespace. Locust puts load on a backend whose pipeline
is simulated (`deploy/qos/sim_server.py`): the real server and `llm.py`, but each question makes
two LLM calls and skips the other services, so it costs nothing. The LLM is a fake one
(`deploy/qos/fake_llm.py`, about 1.4 s per call, with no limit): a single Ollama answers one call
at a time for every copy, so with it more copies cannot answer more. About 12 users fill one copy
(it answers 8 questions at once, and each user pauses 1-2 s between questions).

| Family | What happens | What it shows |
|---|---|---|
| `load` | 1 and 3 copies with 12, 24 and 48 users (full: 6 to 72) | Where answers slow down and start to fail |
| `scaling` | 1, 3 and 6 copies (full: 1, 2, 3, 6), 24 users per copy | How many answers/s more copies give |
| `crash` | One copy's process killed halfway (full: also two at once) | The failed requests and the time without answers |
| `frozen` | A worker node frozen for a minute (`docker pause`), as a hung machine | Kubernetes notices it after 40-50 s, a crash after 1 s |
| `update` | A rolling update during the load | Whether replacing every copy loses requests |
| `llm` | The fake LLM at 5 s per call, then failing 10% of its calls | How trouble at the LLM reaches the users |
| `overload` | 1 copy with 60 users, without and with a limit of 8 waiting questions | Turning questions away at once instead of making everyone wait |

The table, three charts and the request logs go to `deploy/qos/results/<time>/report.md`. All the
kind nodes share this computer, so more copies show the scaling past one copy's limit, not the
gain from more hardware.

### Cache experiment

```
uv run deploy/cluster.py up --local                                            # the cluster's own database, Qdrant and embedder
uv run deploy/cluster.py ingest --from 2026-09-08 --to 2026-09-14 --hours 24   # the golden sample's week, all of it
uv run deploy/qos/cache_experiment.py                                          # 1 user, then 4 users, all 110 golden questions each
uv run deploy/qos/cache_experiment.py --users 4 --same-order                   # 4 users asking each new question at the same moment
```

The golden questions go through the real pipeline in the cluster, starting from an empty template
cache. Each user asks every question once, in its own random order, so later askers can reuse the
templates earlier ones stored, also for other questions of the same shape. The backend says how it
made each answer in response headers (`server.py`): `X-Answer-Path` (`cache_reuse`,
`cache_fallback`, `generated` or `failed`), `X-LLM-Calls`, `X-Jev-Calls` and `Server-Timing`. The
report in `deploy/qos/results/cache-<time>/` shows the share of answers from stored templates as
the cache fills, the response times of reused and new SQL, where the time goes stage by stage, the
paid calls made, and the questions that got new SQL more than once.

**It costs money:** once the cache holds templates, nearly every question goes to Jev (TypeSafe's
paid API), and new SQL takes several calls to the LLM in `.env`. It asks before it starts, and it
refuses to run unless the backend uses the cluster's own Qdrant, since every run empties the
template cache. Loading the whole week takes about 42 GB in Docker.

### Scaling experiment

```
uv run deploy/cluster.py up --local-cache                                   # Qdrant and the embedder in the cluster, the group's database
uv run deploy/qos/scale_experiment.py --dry-run                             # what would run, how many questions, how long
uv run deploy/qos/scale_experiment.py                                       # 10 -> 25 -> 50 -> 100 -> 200 -> 400 users on 1, 3 and 6 copies
uv run deploy/qos/scale_experiment.py --copies 1 --steps 10 50              # only QR6's two loads
uv run deploy/qos/window_experiment.py                                      # QR7: questions over 1, 3 and 7 days
uv run deploy/qos/scale_report.py deploy/qos/results/scale-<time>           # redraw the charts of a run
```

The real pipeline, with the settings of `[ablations.qos]` in `config.toml` (plan generation, no
validation, s=0.65, c=0.70, k=25), which the backend runs when `PIPELINE_ABLATION=qos` is set
(the experiments set it). Each Locust user (`deploy/qos/scale_locustfile.py`) asks random
questions from golden sets A and B and pauses 10-30 s between them; the users grow in steps of
5 minutes, and each run starts from an empty template cache (`--warm` fills it first). The
backend says how it made each answer in its headers: `X-Answer-Path`, `X-LLM-Calls`,
`X-LLM-Tokens`, `X-Jev-Calls`, `X-Jev-Tokens`, `X-DB-Wait-Ms` (time spent waiting for one of the
copy's 10 database connections) and `Server-Timing`.

`deploy/qos/results/scale-<time>/` gets every request (`requests-<copies>c-r<repeat>.csv`), the
CPU and memory of the kind nodes (`resources-*.csv`), a tidy `summary.csv` with one row per copy
count, repeat and step (answers/s, failed share, reuse share, p50/p95/p99 overall, for reused
templates and for new plans, tokens per question, database wait and time per stage group), and
charts as PDF for the paper and PNG: throughput, p95 against the QR5 limits, failed requests
against QR6's 1%, database wait, reuse over time and where the time goes. The first minute of each
step is left out, while the users start.

The time-window experiment asks four questions about 1, 3 and 7 days of the stored week and
compares their database time (`fig_window_relative` against QR7's +20%). The group's database
holds the whole week, so it shows how the time grows with the period a question covers, not with
the stored data.

Both call the real LLM, Jev and the group's database, and ask before they start. The database is
shared: run them when no one else is benchmarking against it. All the kind nodes and Locust share
this computer, so more copies show how far one machine goes, not what more hardware would add.

### Benchmark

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

#### Run the cache tuning screen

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

#### Second shuffled golden set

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
    similarity_threshold=0.65, jev_min_confidence=0.85, candidate_limit=10,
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

#### How a benchmark invocation works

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

#### Results

Everything goes to `benchmark/results/<YYYY-MM-DD_HH-MM-SS>/`:

| File | Contents |
|---|---|
| `manifest.json` | What was run: ablations with their resolved settings, repeats, reference, run order, question limit, git commit and dirty flag, golden-set SHA-256, LLM provider, URL and model, Jev model. No secrets |
| `<ablation>/run-NN/run-NN.json` | One run: the same provenance, Qdrant point counts before and after, plain counts, and per question the outcome, SQL, answer, returned rows, time per stage, LLM calls and tokens, database queries and cache decisions |

Rows are stored as returned up to 1,000 rows. Above that, only the distinct rows with their
counts and a SHA-256 of the full result are kept, and scoring compares through the hash.

#### Analysis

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

`pyproject.toml` declares them and `uv.lock` pins them; commit both. `uv add <package>` and
`uv remove <package>` update both, and `uv lock --upgrade` moves the pins. `uv sync` also
installs the `dev` and `analysis` groups; `uv sync --no-default-groups` installs only what the
server needs. The frontend's packages are managed with npm (`frontend/package.json`).

| Package | Why |
|---|---|
| `fastapi`, `uvicorn` | The HTTP server. FastAPI brings Pydantic, also used for the plan and the config |
| `httpx` | Calls to the LLM, Jev and the embedding service |
| `psycopg[binary,pool]` | PostgreSQL, with a small connection pool |
| `qdrant-client` | Stores and searches the templates |
| `sqlglot` | Parses direct-mode SQL for the read-only check |
| `python-dotenv` | Reads `.env` |
| `pytest`, `locust`, `watchfiles` (dev) | Tests, the load test, and backend reloads in `dev.py` |
| `matplotlib`, `numpy`, `scipy` (analysis) | The benchmark's statistics and charts |
