"""Token-usage charts for benchmark configurations, averaged over replays.

Usage:
    python token_usage_chart.py cumulative <cache_dir> <nocache_dir> <out.png>
    python token_usage_chart.py perquestion <config_dir> <out.png> [window]

Each directory holds run-01/run-01.json, run-02/run-02.json, ...; each JSON file
holds the list of questions of one replay.
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib

# These charts are saved to files; a GUI backend is unnecessary on servers and CI.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

BLUE = "#2a78d6"
GREEN = "#1baf7a"
ORANGE = "#e07b1f"
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e6e5e1"

# Two-sided 95% Student-t critical values, indexed by degrees of freedom.
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
         6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


# ---------------------------------------------------------------- loading

def load_questions(path):
    """Read the question list of one replay (accepts a list or a dict wrapper)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in ("questions", "results"):
            if key in data:
                return data[key]
        raise ValueError(f"{path}: expected a list or a 'questions'/'results' key")
    return data


def load_runs(config_dir):
    """Return one question list per replay, in run order."""
    files = sorted(Path(config_dir).glob("run-*/*.json"))
    if not files:
        raise FileNotFoundError(f"no run-*/*.json files under {config_dir}")
    return [load_questions(f) for f in files]


# ---------------------------------------------------------------- token counting

def source_tokens(source, field, called):
    """Return a source's token count, distinguishing no calls from unknown usage."""
    value = source.get(field)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if not called:
        return 0
    return None


def _sum_or_none(a, b):
    return a + b if a is not None and b is not None else None


def question_token_counts(question):
    """Return input, output and total tokens, or None where usage is incomplete."""
    llm = question.get("llm", {})
    calls = llm.get("calls")
    if not isinstance(calls, int):
        calls = len(llm.get("detail", []))
    jev = question.get("cache", {}).get("jev")

    counts = {}
    for field in ("input_tokens", "output_tokens"):
        llm_count = source_tokens(llm, field, calls > 0)
        jev_count = source_tokens(jev or {}, field, jev is not None)
        counts[field] = _sum_or_none(llm_count, jev_count)

    total = _sum_or_none(counts["input_tokens"], counts["output_tokens"])
    return counts["input_tokens"], counts["output_tokens"], total


def question_token_split(question):
    """Return (llm_total, jev_total, total); each is NaN when usage is incomplete."""
    llm = question.get("llm", {})
    calls = llm.get("calls")
    if not isinstance(calls, int):
        calls = len(llm.get("detail", []))
    jev = question.get("cache", {}).get("jev")

    def source_total(source, called):
        return _sum_or_none(source_tokens(source, "input_tokens", called),
                            source_tokens(source, "output_tokens", called))

    llm_total = source_total(llm, calls > 0)
    jev_total = source_total(jev or {}, jev is not None)
    total = _sum_or_none(llm_total, jev_total)
    return tuple(np.nan if v is None else float(v) for v in (llm_total, jev_total, total))


# ---------------------------------------------------------------- aggregation

def build_matrices(runs):
    """Return x and three (runs x questions) arrays: LLM, Jev and total tokens.

    Questions are aligned across runs by their 'index' (falling back to run order),
    so a question missing from one replay becomes NaN instead of shifting the rest.
    """
    per_run = []
    for questions in runs:
        row = {}
        for position, question in enumerate(questions, start=1):
            row[question.get("index", position)] = question_token_split(question)
        per_run.append(row)

    x = np.asarray(sorted({i for row in per_run for i in row}))
    shape = (len(runs), len(x))
    llm, jev, total = (np.full(shape, np.nan) for _ in range(3))
    column = {value: j for j, value in enumerate(x)}
    for r, row in enumerate(per_run):
        for index, (l, j, t) in row.items():
            llm[r, column[index]], jev[r, column[index]], total[r, column[index]] = l, j, t
    return x, llm, jev, total


def nan_mean(a, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def rolling_mean(matrix, window):
    """Centred rolling mean along questions, computed separately for every run."""
    half = window // 2
    out = np.full_like(matrix, np.nan)
    for i in range(matrix.shape[1]):
        out[:, i] = nan_mean(matrix[:, max(0, i - half): i + half + 1], axis=1)
    return out


def mean_and_ci(matrix):
    """Mean across runs and the half-width of the 95% CI (NaN with fewer than 2 runs)."""
    n = np.sum(~np.isnan(matrix), axis=0)
    mean = nan_mean(matrix, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sd = np.nanstd(matrix, axis=0, ddof=1)
    t = np.asarray([T_975.get(int(k) - 1, 1.96) if k >= 2 else np.nan for k in n])
    return mean, t * sd / np.sqrt(np.maximum(n, 1))


# ---------------------------------------------------------------- plotting

def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_MUTED,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "legend.frameon": False,
        "font.size": 10,
    })


def plot_cumulative(cache_runs, nocache_runs, path: Path):
    """Cumulative tokens over the question stream: cache enabled vs. no cache.

    Both configurations replay the same questions in the same order, so the gap
    between the lines is the tokens saved by reusing templates (paired by question).
    """
    x, _, _, cached = build_matrices(cache_runs)
    x0, _, _, baseline = build_matrices(nocache_runs)
    if not np.array_equal(x, x0):
        raise ValueError("the two configurations do not cover the same questions")
    for name, m in (("cache", cached), ("no-cache", baseline)):
        if np.isnan(m).any():
            print(f"warning: {name} runs have questions with incomplete token counts; "
                  "they are counted as 0 in the cumulative sums")

    def cumulative(m):
        return np.cumsum(np.nan_to_num(m, nan=0.0), axis=1)

    series = [
        ("No cache (every question generated)", cumulative(baseline), ORANGE, "--"),
        ("Cache enabled (self-evolving)", cumulative(cached), BLUE, "-"),
    ]

    _style()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    means = {}
    for label, cum, color, style in series:
        mean, ci = mean_and_ci(cum)
        means[label] = mean
        ax.plot(x, mean, color=color, linestyle=style, linewidth=2.2, label=label, zorder=3)
        if cum.shape[0] >= 2:
            ax.fill_between(x, mean - ci, mean + ci, color=color, alpha=0.15,
                            linewidth=0, zorder=2)

    base, cach = means[series[0][0]], means[series[1][0]]
    ax.fill_between(x, cach, base, where=base >= cach, color=GREEN, alpha=0.12,
                    linewidth=0, zorder=1, label="Tokens saved")
    ax.fill_between(x, cach, base, where=base < cach, color="#d64545", alpha=0.12,
                    linewidth=0, zorder=1, label="Extra tokens (Jev overhead)")
    saving = 100 * (1 - cach[-1] / base[-1])
    ax.annotate(f"{saving:.1f}% fewer tokens\nafter {int(x[-1])} questions",
                xy=(x[-1], (base[-1] + cach[-1]) / 2), xytext=(-12, 0),
                textcoords="offset points", ha="right", va="center",
                fontsize=9, color=TEXT)

    ax.set_title("Cumulative token usage over the question stream", pad=22)
    ax.text(0, 1.02,
            f"Mean over {len(cache_runs)} replays (cache) and {len(nocache_runs)} replays "
            "(no cache), same questions in the same order · band = 95% CI across runs",
            transform=ax.transAxes, fontsize=8, color=TEXT_MUTED, va="bottom")
    ax.set_xlabel("Question (run order)")
    ax.set_ylabel("Cumulative tokens (LLM + Jev)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylim(bottom=0)
    ax.set_xlim(x.min() - 0.7, x.max())
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    print(f"final mean tokens: no cache {base[-1]:,.0f}, cache {cach[-1]:,.0f} "
          f"({saving:.1f}% saved)")
    for q in (25, 50, 75):
        j = min(int(np.searchsorted(x, q)), len(x) - 1)
        print(f"after q{int(x[j])}: saved {100 * (1 - cach[j] / base[j]):+.1f}%")


def plot_token_usage(runs, path: Path, window: int = 10):
    """Per-question mean over replays, with a rolling mean and 95% CI (single panel)."""
    x, _, _, total = build_matrices(runs)
    per_question_mean = nan_mean(total, axis=0)
    roll_mean, roll_ci = mean_and_ci(rolling_mean(total, window))

    _style()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ok = ~np.isnan(per_question_mean)
    if ok.any():
        ax.scatter(x[ok], per_question_mean[ok], color=BLUE, s=22, alpha=0.35,
                   edgecolor="none", zorder=2,
                   label=f"Mean of {len(runs)} runs, per question")
        good = ~np.isnan(roll_mean)
        ax.plot(x[good], roll_mean[good], color=BLUE, linewidth=2.2, zorder=3,
                label=f"Rolling mean ({window} questions)")
        if len(runs) >= 2:
            ax.fill_between(x[good], (roll_mean - roll_ci)[good], (roll_mean + roll_ci)[good],
                            color=BLUE, alpha=0.15, linewidth=0, zorder=1,
                            label="95% CI across runs")
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("Token usage per question", pad=22)
    ax.set_xlabel("Question (run order)")
    ax.set_ylabel("Tokens (LLM + Jev)")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "cumulative":
        plot_cumulative(load_runs(sys.argv[2]), load_runs(sys.argv[3]), Path(sys.argv[4]))
    elif mode == "perquestion":
        win = int(sys.argv[4]) if len(sys.argv) > 4 else 10
        plot_token_usage(load_runs(sys.argv[2]), Path(sys.argv[3]), window=win)
    else:
        raise SystemExit(__doc__)