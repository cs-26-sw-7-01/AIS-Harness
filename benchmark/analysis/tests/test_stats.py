import pytest

from benchmark.analysis.stats import median, paired_bootstrap, t_interval


def test_t_interval_matches_a_hand_calculation():
    assert t_interval([0.8]) is None
    # mean 0.8, standard deviation 0.014142, standard error 0.0063246, t(4) = 2.776
    low, high = t_interval([0.78, 0.80, 0.82, 0.80, 0.80])
    assert low == pytest.approx(0.782440, abs=1e-5)
    assert high == pytest.approx(0.817560, abs=1e-5)
    # Identical runs give a zero-width interval, and it never leaves 0..1.
    assert t_interval([1.0, 1.0, 1.0]) == [1.0, 1.0]
    assert t_interval([0.9, 1.0])[1] == 1.0


def test_median_handles_even_and_odd_counts():
    assert median([3.0, 1.0, 2.0]) == 2.0
    assert median([4.0, 1.0, 2.0, 3.0]) == 2.5


def test_paired_bootstrap_finds_no_difference_where_there_is_none():
    none = paired_bootstrap([0.0] * 50)
    assert (none["accuracy_difference"], none["ci95"], none["p_value"]) == (0.0, [0.0, 0.0], 1.0)

    # Wins and losses that cancel out.
    balanced = paired_bootstrap([1.0 if index % 2 == 0 else -1.0 for index in range(100)])
    assert balanced["accuracy_difference"] == 0.0
    assert balanced["ci95"][0] < 0.0 < balanced["ci95"][1]
    assert balanced["p_value"] == 1.0


def test_paired_bootstrap_finds_a_clear_improvement_and_is_repeatable():
    # The same improvement on every question cannot be chance.
    everywhere = paired_bootstrap([0.1] * 50)
    assert everywhere["accuracy_difference"] == pytest.approx(0.1)
    assert everywhere["p_value"] < 0.001

    # 30 questions better, 5 worse, 65 unchanged.
    clear = [1.0] * 30 + [-1.0] * 5 + [0.0] * 65
    improved = paired_bootstrap(clear)
    assert improved["accuracy_difference"] == pytest.approx(0.25)
    assert 0.1 < improved["ci95"][0] and improved["ci95"][1] < 0.4
    assert improved["p_value"] < 0.001
    assert improved == paired_bootstrap(clear)
