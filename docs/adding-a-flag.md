# Adding a pipeline flag

This guide adds a new setting to the pipeline so the benchmark can switch it on and off. The example is a second validation layer that runs after the existing one, controlled by a flag called `second_validation`.

You only touch the pipeline and the config. The benchmark picks the new setting up by itself: every ablation can set it, and it is written into the result files together with the rest of the ablation's pipeline settings.

## 1. Add the field to `PipelineConfig`

`src/core/config.py`:

```python
@dataclass(config=STRICT)
class PipelineConfig:
    ...
    validate: bool
    # Run the second validation layer after the first one.
    second_validation: bool
    sql_generation: Literal["plan", "direct"]
```

Pydantic checks the type when the config loads. For a number with a range, use `Annotated[float, Field(ge=0, le=1)]` as the other fields do.

## 2. Add it to `[pipeline]` in `config.toml`

```toml
# Run the second validation layer after the first one.
second_validation = false
```

This line is required. Every `[pipeline]` key must be present, so the config fails to load without it.

Use the value that keeps the server's current behaviour, here `false`. Change it to `true` only when you want the server itself to use the new layer.

## 3. Use the flag in the pipeline

`src/pipeline.py`, in `generate_new_sql`. `config` is already in scope there, and `validate` is used the same way:

```python
if config.validate:
    with report.stage("validation"):
        validated = validate(draft_sql, question, template, corrected_question, regenerate)
    if config.second_validation:
        with report.stage("second_validation"):
            validated = second_validate(validated, question)
    report.sql, report.rows, report.validation_retries = validated.sql, validated.rows, validated.retries
    template, corrected_question = validated.template, validated.corrected_question
else:
    with report.stage("db_query"):
        report.sql, report.rows = draft_sql, query_db(draft_sql)
```

Wrap new work in `with report.stage("<name>"):`. Its time, and the LLM calls and database queries made inside it, then show up under that stage in the run files and in `benchmark/analysis/plot_run.py`, without extra code. New LLM calls go through `llm.prompt_llm(..., purpose="<name>")` and new queries through `db.query_db`, which record themselves in the report.

## 4. Optional: reject combinations that make no sense

If the second layer only makes sense together with the first, add a check to `resolve_ablation` and `parse_config` in `src/core/config.py`. The simplest way is a small function that both call with the `PipelineConfig` they built:

```python
def check_pipeline(pipeline: PipelineConfig, section: str) -> None:
    if pipeline.second_validation and not pipeline.validate:
        raise ValueError(f"[{section}] second_validation needs validate = true")
```

Call it for `[pipeline]` and for every ablation, so a bad combination fails at startup instead of halfway through a benchmark.

## 5. Add an ablation

```toml
[ablations.second_validation]
second_validation = true
repeats = 10
```

`[ablations.full]` does not set the key, so it inherits `false` from `[pipeline]`. Comparing the two ablations measures exactly the effect of the second layer. There are no command-line arguments: list the ablations to run under `[benchmark]` in `config.toml`, then start the benchmark:

```toml
[benchmark]
ablations = ["full", "second_validation"]
limit = 3
```

```
uv run -m benchmark.main
```

Try it on a few questions first with `limit = 3` and `repeats = 1`. Remove `limit` to run the whole golden set.

## 6. Tests

- `tests/unit/test_config.py` has a hand-written `[pipeline]` in its `BASE` string. Add `second_validation = false` to it, or every test that parses it fails.
- If you added the check from step 4, add a line to the `test_a_bad_config_is_rejected` table: `second_validation = true` with `validate = false` must be rejected.
- `tests/unit/test_pipeline.py` replaces every other module with a fake. Add a test that the new stage runs when the flag is on, for example by checking `"second_validation" in report.stage_ms`, and that it does not run when the flag is off.
- The other tests load the real `config.toml` and need no change.

Run the unit tests with `uv run pytest -q tests/unit`.

## Checklist

- [ ] Field in `PipelineConfig` (`src/core/config.py`)
- [ ] Key in `[pipeline]` with the current behaviour as its value (`config.toml`)
- [ ] Flag used in the pipeline, with new work wrapped in `report.stage(...)` (`src/pipeline.py`)
- [ ] Optional check in `src/core/config.py`
- [ ] Ablation in `config.toml`, listed under `[benchmark]`
- [ ] `BASE` in `tests/unit/test_config.py` updated, and a pipeline test for the new stage
