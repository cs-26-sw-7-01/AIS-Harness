"""The statistics in the summary: a t interval over runs and a paired bootstrap over questions."""

import numpy as np
from scipy import stats

BOOTSTRAP_RESAMPLES = 10_000
# Fixed, so the same result files always give the same summary.
BOOTSTRAP_SEED = 0x5EED_2026


def mean(values):
    return float(np.mean(values)) if len(values) else 0.0


def median(values):
    return float(np.median(values)) if len(values) else 0.0


def t_interval(values):
    """95% confidence interval for the mean of per-run accuracies, clipped to 0..1.

    Student's t over the runs. None with fewer than two runs.
    """
    n = len(values)
    if n < 2:
        return None
    center = mean(values)
    margin = stats.t.ppf(0.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n)
    return [max(center - margin, 0.0), min(center + margin, 1.0)]


def paired_bootstrap(differences, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """Is an ablation really better or worse than the reference?

    `differences` holds, per question, the ablation's pass rate minus the reference's.
    Questions are resampled with replacement. The two-sided p-value is the share of resamples
    whose mean lies at least as far from the observed mean as the observed mean lies from zero.
    """
    differences = np.asarray(differences, dtype=float)
    n = len(differences)
    observed = float(differences.mean())
    rng = np.random.default_rng(seed)
    resampled = differences[rng.integers(0, n, size=(resamples, n))].mean(axis=1)

    as_extreme = int(np.sum(np.abs(resampled - observed) >= abs(observed) - 1e-12))
    low, high = np.percentile(resampled, [2.5, 97.5])
    return {
        "questions": n,
        "accuracy_difference": observed,
        "ci95": [float(low), float(high)],
        "p_value": (as_extreme + 1) / (resamples + 1),
    }
