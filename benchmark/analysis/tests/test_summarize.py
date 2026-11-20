from benchmark.analysis.summarize import by_question, summarize


def question(question_id, passed):
    """A question as it appears in a run file, with only the fields the summary reads."""
    return {
        "id": question_id,
        "outcome": {"passed": passed, "status": "ok", "path": "generated"},
        "time": {"total_ms": 100.0, "stages": {"jev": 5.0}},
        "llm": {"calls": 2},
    }


def runs(results):
    """Two questions, q1 and q2, with whether each passed in every run."""
    return [by_question({"questions": [question("q1", q1), question("q2", q2)]}) for q1, q2 in results]


def test_summary_compares_pass_rates_question_by_question():
    # Reference: q1 passes in both runs, q2 in neither. Ablation: q1 in one run, q2 in both.
    reference = runs([(True, False), (True, False)])
    ablation = runs([(True, True), (False, True)])

    summary = summarize("ablation", {}, ablation, reference)
    assert summary["accuracy_per_run"] == [1.0, 0.5]
    assert summary["accuracy_mean"] == 0.75
    assert (summary["runs"], summary["questions"]) == (2, 2)
    assert (summary["llm_calls_per_question"], summary["jev_calls_per_question"]) == (2.0, 1.0)

    # Differences per question: q1 0.5 - 1.0, q2 1.0 - 0.0.
    comparison = summary["vs_reference"]
    assert (comparison["questions"], comparison["accuracy_difference"]) == (2, 0.25)


def test_the_reference_is_not_compared_with_itself():
    assert summarize("reference", {}, runs([(True, False)]))["vs_reference"] is None
