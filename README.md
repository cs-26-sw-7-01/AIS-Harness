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
| `answer.py` | The text answer, formatted from the rows |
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

The answer is `{"vessels": [<rows>], "answer": "<text>"}`; a failure is status 500 with the
failing stage in `detail`. The API description is at `/docs`. At startup the server creates the
Qdrant collection if it is missing. Every log line carries a request id, which the frontend sends
with its question, so a question can be followed from the browser into the server logs.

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
team's servers (`deploy/k8s/local.yaml`), and `ingest` fills the database with AIS data:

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

`run_query` in `src/pipeline.py` runs these steps. Each is timed as a named stage, and every LLM
call and database query is recorded under its stage; the benchmark stores all of it.

1. **Find a stored template.** The embedding service turns the question into a vector
   (`embed_question`); Qdrant returns at most `candidate_limit` stored questions that are at least
   `similarity_threshold` similar (`qdrant_search`); Jev picks the template that fits, or none
   (`jev`). A pick below `jev_min_confidence` is not reused.
2. **Reuse it** (path `cache_reuse`): fill in its parameters from the new question and run it
   (`template_resolve`, `db_query`). Reused templates are not validated again. If the parameters
   cannot be filled in, go on to step 3 (path `cache_fallback`).
3. **Generate new SQL** (path `generated`): the LLM writes a query plan and a corrected question,
   and the plan is built into SQL from fixed blocks (`plan_generation`, `plan_resolve`), or the
   LLM writes the SQL itself in [direct mode](#direct-mode). With `validate = true` the SQL is
   [validated](#validation); otherwise it just runs.
4. **Store the template** in Qdrant under the corrected question, without its values
   (`store_embed`, `store_insert`). If storing fails, the question is still answered.
5. **Answer** (`answer`): a sentence formatted from the rows by `answer.py`, without an LLM, so it
   cannot contradict the data.

### Templates and parameters

A template is a query with named parameter slots. A slot's `extractor` says what it holds:

| Extractor | Value |
|---|---|
| `mmsi` | A nine-digit MMSI |
| `callsign` | The value after a "call sign" label, upper-cased |
| `imo` | The seven digits after an "IMO" label |
| `number` | A number next to a comparison ("longer than 200", "12,5") |
| `explicit_date` | One day, minute or moment |
| `date_range_start`, `date_range_end` | The ends of a period |
| `vessel_name_from_db`, `ship_type_from_db` | A vessel name or ship type that exists in the database |
| `zone_name_from_db` | A place in the `zone` table |

A template has at most one slot per extractor, and a requested limit ("the 5 fastest") is part
of the template. `src/caching/resolve.py` fills the slots: for a new template it checks the
values the LLM gave; for a reused one it extracts them from the new question with plain code
(`parameters.py`), matching names, ship types and zones against the database. The slots it cannot
fill go to one LLM call (`fill_missing.py`) that must quote the words each value came from. Those
are checked: the words are in the question, a database value is one of at most 16 candidates, a
number keeps the template's operator, and a date range does not run backwards. The call has a
20 s timeout and a 16,000-byte limit; when it fails, a new template is generated.

### Data

- **Times** keep the question's precision: a day, a minute or an exact second. A day or a minute
  becomes a range (`ts_raw >= start AND ts_raw < end`), so Postgres skips the daily tables it
  does not need. One vessel at a minute or moment gives its newest report in it, unless the plan
  orders or limits itself. A value without a moment ("how long is WISMAR") gives the vessel's
  most common value, with placeholders such as `NULL` and `Unknown` ranked last.
- **`ais_all`** holds every position report (Class A and B transponders). **`vessels`** is a
  materialized view with one row per vessel: its most common name, ship type and other static
  details. Names and ship types are matched against it, loaded once per server start.
- **Zones** ("near Esbjerg") match `zone.name`, `asciiname` and `alternatenames`. Zone rows are
  points: a report within 10 km of any zone with the name matches (`ST_DWithin`, written to use
  the daily tables' GiST index).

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
| `jev_template_detail` | `"select_only"` (intent and columns) or `"full"` (also filters, slots, ordering and limit) |
| `jev_timeout_secs` | Timeout of the Jev call |
| `jev_min_confidence` | Jev picks below this (0-1) are not reused; 0 reuses them all |
| `validate` | Validate new SQL with the LLM |
| `sql_generation` | `"plan"` or `"direct"` |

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

### Benchmark

```
uv run -m benchmark.main                          # run what [benchmark] in config.toml says
uv run benchmark/analysis/summarize.py <time>     # compare the ablations
```

It runs the golden set (`benchmark/golden_sample.json`, 110 questions with their expected rows)
through each ablation. **It empties the Qdrant collection before every run and calls the paid
APIs for every question**, so don't point it at templates you want to keep, and try `limit` first.

- **Order:** ablations run round-robin, rotating every round, so none always gets the cold start.
- **A run:** Qdrant is emptied, then the questions run in file order. The run file is saved after
  every question, atomically, so a crash loses at most one question.
- **Scoring:** a question passes when its rows equal `expected_data` exactly (columns, values and
  order); errors fail. Time questions use minute precision and the newest report in that minute.

Results go to `benchmark/results/<time>/`: `manifest.json` (what ran: the settings, repeats,
order, git commit, golden-set hash, LLM and Jev models; no secrets) and
`<ablation>/run-NN/run-NN.json` (per question: outcome, SQL, answer, rows, stage times, LLM calls
and tokens, database queries and cache decisions). Results above 1,000 rows keep the distinct
rows with their counts and a SHA-256 of the whole result.

The analysis scripts only read results, so they also work on old ones:

```
uv run benchmark/analysis/summarize.py <time> --reference no_validation
uv run benchmark/analysis/mean_runs.py <time>                     # mean and spread per ablation: runs_mean.txt
uv run benchmark/analysis/plot_run.py <time>/<ablation>/run-01    # where one run's time went: stats.txt and charts
```

`summarize.py` writes `summary.txt` and `summary.json`. Per ablation: the accuracy with a 95% t
interval over the runs (needs 2 or more), the difference from the reference with a paired
bootstrap interval and p-value (10,000 resamples, fixed seed), the error and reuse rates, the mean
and median latency, and LLM and Jev calls per question. Then the accuracy per question category
(static or time-dependent, how the vessel is identified, what is asked), worked out from the
questions themselves, and warnings about incomplete or mismatched runs.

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
