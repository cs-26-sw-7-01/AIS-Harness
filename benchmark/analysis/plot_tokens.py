"""Token-usage chart for the questions in one benchmark run."""

from pathlib import Path

import matplotlib

# These charts are saved to files; a GUI backend is unnecessary on servers and CI.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

BLUE = "#2a78d6"
GREEN = "#1baf7a"
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e6e5e1"


def source_tokens(source, field, called):
    """Return a source's token count, distinguishing no calls from unknown usage."""
    value = source.get(field)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if not called:
        return 0
    return None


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
        counts[field] = (
            llm_count + jev_count
            if llm_count is not None and jev_count is not None
            else None
        )

    total = (
        counts["input_tokens"] + counts["output_tokens"]
        if counts["input_tokens"] is not None and counts["output_tokens"] is not None
        else None
    )
    return counts["input_tokens"], counts["output_tokens"], total


def plot_token_usage(questions, path: Path):
    """Plot total reported tokens per question and the overall linear trend."""
    x = np.asarray([q.get("index", index) for index, q in enumerate(questions, start=1)])
    counts = [question_token_counts(question) for question in questions]
    totals = [total for _, _, total in counts]
    known = np.asarray([value is not None for value in totals])
    total_values = np.asarray([value if value is not None else np.nan for value in totals], dtype=float)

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
    fig, ax = plt.subplots(figsize=(10, 5.2))
    if known.any():
        ax.scatter(x[known], total_values[known], color=BLUE, s=38, alpha=0.8,
                   edgecolor=SURFACE, linewidth=1, zorder=3,
                   label="Reported tokens per question")

        known_x, known_y = x[known], total_values[known]
        if known.sum() >= 2 and np.unique(known_x).size >= 2:
            slope, intercept = np.polyfit(known_x, known_y, 1)
            ax.plot(known_x, slope * known_x + intercept, color=GREEN, linestyle="--",
                    linewidth=1.5, label=f"Linear trend: {slope:+,.1f} tokens/question")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
        ax.set_ylim(bottom=0)
        if np.nanmax(total_values) == 0:
            ax.set_ylim(0, 1)
    else:
        ax.text(0.5, 0.5, "No complete token counts reported for these questions",
                transform=ax.transAxes, ha="center", va="center", color=TEXT_MUTED)

    ax.set_title("Token usage per question", loc="left", pad=20)
    ax.text(0, 1.015,
            f"LLM + Jev input and output tokens · {known.sum()}/{len(questions)} questions with complete counts · "
            "trend is descriptive of this benchmark snapshot",
            transform=ax.transAxes, fontsize=8, color=TEXT_MUTED, va="bottom")
    ax.set_xlabel("Question (run order)")
    ax.set_ylabel("Tokens")
    ax.set_xlim(left=0.3)
    if len(x):
        ax.set_xticks(x[::5] if len(x) > 20 else x)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
