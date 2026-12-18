from itertools import product

import pytest

from src.core.config import load_config, parse_config

BASE = """
[server]
address = "0.0.0.0:8080"

[pipeline]
qdrant_collection = "test"
qdrant_threshold = 0.65
qdrant_candidate_limit = 10
jev_timeout_secs = 30
jev_confidence_requirement = 0.85
validate = true
sql_generation = "plan"
cache = true

[benchmark]
ablations = ["full", "no_validation"]

[ablations.full]

[ablations.no_validation]
validate = false
repeats = 3
"""


def test_the_real_config_file_loads_with_the_server_defaults():
    config = load_config()
    pipeline = config.pipeline

    assert (pipeline.qdrant_collection, pipeline.sql_generation) == ("sql_queries", "plan")
    assert pipeline.jev_confidence_requirement == 0.85
    assert pipeline.cache is True
    assert config.ablations["baseline"].pipeline.cache is False


def test_the_selected_tuning_grid_covers_every_combination_twice():
    config = load_config()
    selected = [config.ablations[name] for name in config.benchmark.ablations]

    assert len(selected) == 36
    assert all(name.startswith("tune_") for name in config.benchmark.ablations)
    assert sum(ablation.repeats for ablation in selected) == 72
    assert all(ablation.repeats == 2 for ablation in selected)
    combinations = {
        (ablation.pipeline.qdrant_threshold, ablation.pipeline.jev_confidence_requirement,
         ablation.pipeline.qdrant_candidate_limit)
        for ablation in selected
    }
    assert combinations == set(product([0.50, 0.65, 0.80], [0.00, 0.50, 0.70, 0.85], [10, 25, 254]))
    for ablation in selected:
        assert ablation.pipeline.qdrant_collection == "sql_queries_benchmark_tuning"
        assert ablation.pipeline.qdrant_collection != config.pipeline.qdrant_collection
        assert ablation.pipeline.sql_generation == "plan"
        assert ablation.pipeline.validate is True
        assert ablation.pipeline.cache is True
        assert ablation.origin is False
    assert config.benchmark.limit == 110
    assert config.benchmark.reference == "tune_s065_c085_k10"
    reference = config.ablations[config.benchmark.reference].pipeline
    assert (reference.qdrant_threshold, reference.jev_confidence_requirement, reference.qdrant_candidate_limit) == (0.65, 0.85, 10)


def test_an_ablation_is_the_pipeline_with_only_its_own_keys_changed():
    config = parse_config(BASE)
    full, no_validation = config.ablations["full"], config.ablations["no_validation"]

    assert full.pipeline == config.pipeline
    assert full.repeats == 1
    assert full.origin is False
    assert no_validation.pipeline.validate is False
    assert no_validation.pipeline.cache is True
    assert no_validation.pipeline.qdrant_candidate_limit == 10
    assert no_validation.repeats == 3


def test_the_benchmark_reference_is_the_first_ablation_unless_set():
    assert parse_config(BASE).benchmark.reference == "full"

    with_reference = BASE.replace('ablations = ["full", "no_validation"]',
                                  'ablations = ["full", "no_validation"]\nreference = "no_validation"')
    assert parse_config(with_reference).benchmark.reference == "no_validation"


def test_origin_scoring_can_be_enabled_for_an_ablation():
    config = parse_config(BASE.replace("[ablations.full]\n", "[ablations.full]\norigin = true\n"))

    assert config.ablations["full"].origin is True
    assert config.ablations["no_validation"].origin is False


@pytest.mark.parametrize("old, new", [
    ("qdrant_threshold = 0.65", "qdrant_threshold = 1.5"),   # out of range
    ("qdrant_candidate_limit = 10", "qdrant_candidate_limit = 0"),                 # out of range
    ("jev_confidence_requirement = 0.85", "jev_confidence_requirement = 1.1"),       # out of range
    ('sql_generation = "plan"', 'sql_generation = "magic"'),
    ("cache = true", ""),                                           # missing key
    ("validate = true\n", ""),                                       # missing key
    ("validate = true\n", "validate = true\nmax_answer_data_chars = 4000\n"),  # removed key
    ("validate = false", "validat = false"),                         # misspelled key in an ablation
    ("repeats = 3", "repeats = 0"),
    ("repeats = 3", "repeats = 2.0"),                                # not a whole number
    ("repeats = 3", "repeats = true"),
    ('[ablations.full]\n', '[ablations.full]\norigin = "true"\n'),
    ('ablations = ["full", "no_validation"]', 'ablations = ["missing"]'),
    ('ablations = ["full", "no_validation"]', 'ablations = ["full", "full"]'),
    ('ablations = ["full", "no_validation"]', 'ablations = ["full"]\nreference = "no_validation"'),
])
def test_a_bad_config_is_rejected(old, new):
    assert old in BASE
    with pytest.raises(ValueError):
        parse_config(BASE.replace(old, new))


def test_removed_jev_template_detail_config_is_rejected():
    with pytest.raises(ValueError):
        parse_config(BASE.replace("qdrant_candidate_limit = 10", 'qdrant_candidate_limit = 10\njev_template_detail = "full"'))


def test_an_ablation_name_must_be_usable_as_a_directory_name():
    with pytest.raises(ValueError, match="may only contain letters"):
        parse_config(BASE + '\n[ablations."no validation"]\n')
    assert "with-dash_1" in parse_config(BASE + "\n[ablations.with-dash_1]\n").ablations
