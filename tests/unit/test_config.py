import pytest

from config import load_config, parse_config

BASE = """
[server]
address = "0.0.0.0:8080"

[pipeline]
qdrant_collection = "test"
similarity_threshold = 0.65
candidate_limit = 10
jev_template_detail = "select_only"
jev_timeout_secs = 30
validate = true
max_answer_data_chars = 4000

[benchmark]
ablations = ["full", "no_validation"]

[ablations.full]

[ablations.no_validation]
validate = false
repeats = 3
"""


def test_the_real_config_file_loads():
    config = load_config()
    assert config.benchmark.ablations
    assert 0 <= config.pipeline.similarity_threshold <= 1


def test_an_ablation_is_the_pipeline_with_only_its_own_keys_changed():
    config = parse_config(BASE)
    full, no_validation = config.ablations["full"], config.ablations["no_validation"]

    assert full.pipeline == config.pipeline
    assert full.repeats == 1
    assert no_validation.pipeline.validate is False
    assert no_validation.pipeline.candidate_limit == 10
    assert no_validation.repeats == 3


@pytest.mark.parametrize("old, new", [
    ("similarity_threshold = 0.65", "similarity_threshold = 1.5"),   # out of range
    ("candidate_limit = 10", "candidate_limit = 0"),                 # out of range
    ('jev_template_detail = "select_only"', 'jev_template_detail = "everything"'),
    ("validate = true\n", ""),                                       # missing key
    ("validate = false", "validat = false"),                         # misspelled key in an ablation
    ('ablations = ["full", "no_validation"]', 'ablations = ["missing"]'),
])
def test_a_bad_config_is_rejected(old, new):
    assert old in BASE
    with pytest.raises(ValueError):
        parse_config(BASE.replace(old, new))
