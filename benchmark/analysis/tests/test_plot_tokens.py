from benchmark.analysis.plot_run import WORK_ORDER, work_breakdown
from benchmark.analysis.plot_tokens import plot_token_usage, question_token_counts


def test_question_token_counts_include_llm_and_jev_usage():
    question = {
        "llm": {"calls": 2, "input_tokens": 1000, "output_tokens": 50},
        "cache": {"jev": {"input_tokens": 100, "output_tokens": 2}},
    }

    assert question_token_counts(question) == (1100, 52, 1152)


def test_question_token_counts_treat_no_calls_as_zero_and_missing_usage_as_unknown():
    assert question_token_counts({"llm": {"calls": 0}, "cache": {"jev": None}}) == (0, 0, 0)

    question = {
        "llm": {"calls": 1, "input_tokens": 1000, "output_tokens": 50},
        "cache": {"jev": {"input_tokens": None, "output_tokens": None}},
    }
    assert question_token_counts(question) == (None, None, None)


def test_work_breakdown_covers_every_chart_group_and_sums_to_question_time():
    question = {
        "time": {"total_ms": 100, "stages": {"embed_question": 1}},
        "llm": {"detail": [{"purpose": "extract_parameters", "ms": 5, "stage": "template_resolve"}]},
        "db": {"total_ms": 10, "detail": []},
    }

    breakdown = work_breakdown(question)

    assert set(WORK_ORDER + ["Other"]) == set(breakdown)
    assert breakdown["LLM: parameter extraction"] == 5
    assert sum(breakdown.values()) == 100


def test_plot_token_usage_writes_a_chart_with_partial_coverage(tmp_path):
    questions = [
        {"index": 1, "llm": {"calls": 1, "input_tokens": 10, "output_tokens": 2}, "cache": {"jev": None}},
        {"index": 2, "llm": {"calls": 1, "input_tokens": None, "output_tokens": None}, "cache": {"jev": None}},
    ]

    path = tmp_path / "token_usage_per_question.png"
    plot_token_usage(questions, path)

    assert path.is_file()
    assert path.stat().st_size > 0
