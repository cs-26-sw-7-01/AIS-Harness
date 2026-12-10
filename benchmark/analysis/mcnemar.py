"""McNemar's test on the majority-vote correctness of the ablations of one matrix.

    python analysis/mcnemar.py results/<matrix>

An ablation is run several times with the same configuration. A question counts as correct
for the ablation when it passed in more than half of those runs (a tie counts as wrong).
Every pair of ablations is then compared on the questions both have: b questions only the
first passes, c questions only the second passes. The exact McNemar test asks whether b and c
differ more than chance allows. The p-values are adjusted with Holm's method, because every
pair of the matrix is tested.

Writes mcnemar.txt, mcnemar.json and mcnemar.png into the matrix directory.
"""

import json
import sys
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest

import results
from plot_run import GRID, SERIES, SURFACE, TEXT, TEXT_MUTED

ALPHA = 0.05


# ---- Majority vote ----

def majority_vote(runs):
    """{question id: passed in more than half of the runs}. `runs` are run files."""
    passes = {}
    for run in runs:
        for question in run["questions"]:
            passes.setdefault(question["id"], []).append(question["outcome"]["passed"])
    return {question_id: sum(results_) > len(results_) / 2 for question_id, results_ in passes.items()}


# ---- The test ----

def mcnemar(first, second):
    """Exact McNemar test of two {question id: correct} dicts, on the questions in both."""
    shared = first.keys() & second.keys()
    only_first = sum(first[q] and not second[q] for q in shared)
    only_second = sum(second[q] and not first[q] for q in shared)
    disagreements = only_first + only_second
    p_value = binomtest(only_first, disagreements, 0.5).pvalue if disagreements else 1.0
    return {"questions": len(shared), "only_first": only_first, "only_second": only_second, "p_value": p_value}


def holm(p_values):
    """Holm-adjusted p-values, in the order given."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    highest = 0.0
    for rank, i in enumerate(order):
        highest = max(highest, min(1.0, p_values[i] * (len(p_values) - rank)))
        adjusted[i] = highest
    return adjusted


def compare_all(votes):
    """The majority accuracy of every ablation and the test of every pair, best ablation first."""
    names = sorted(votes, key=lambda name: (-sum(votes[name].values()) / len(votes[name]), name))
    accuracy = [
        {"name": name, "questions": len(votes[name]), "correct": sum(votes[name].values()),
         "accuracy": sum(votes[name].values()) / len(votes[name])}
        for name in names
    ]
    pairs = [{"first": a, "second": b, **mcnemar(votes[a], votes[b])} for a, b in combinations(names, 2)]
    for pair, adjusted in zip(pairs, holm([pair["p_value"] for pair in pairs])):
        pair["p_holm"] = adjusted
    return {"alpha": ALPHA, "accuracy": accuracy, "pairs": pairs}


# ---- mcnemar.txt ----

def p_text(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def table(headers, rows):
    """First column left-aligned, the others right-aligned."""
    widths = [max(len(str(row[column])) for row in [headers, *rows]) for column in range(len(headers))]
    lines = ["  ".join(f"{cell:<{w}}" if i == 0 else f"{cell:>{w}}" for i, (cell, w) in enumerate(zip(row, widths))).rstrip()
             for row in [headers, *rows]]
    lines.insert(1, "-" * len(lines[0]))
    return "\n".join(lines)


def render(matrix_dir, comparison, run_counts):
    accuracy_rows = [[a["name"], str(run_counts[a["name"]]), f"{a['correct']}/{a['questions']}", f"{a['accuracy'] * 100:.1f}%"]
                     for a in comparison["accuracy"]]
    pair_rows = [
        [f"{p['first']} vs {p['second']}", str(p["only_first"]), str(p["only_second"]), p_text(p["p_value"]),
         p_text(p["p_holm"]), "yes" if p["p_holm"] < comparison["alpha"] else "no"]
        for p in comparison["pairs"]
    ]
    return "\n".join([
        f"McNemar on majority-vote correctness, matrix {matrix_dir.name}",
        "",
        table(["Ablation", "runs", "majority correct", "accuracy"], accuracy_rows),
        "",
        table(["Pair", "only first", "only second", "p", "p (Holm)", f"p < {comparison['alpha']}"], pair_rows),
        "",
        "majority     a question is correct for an ablation when it passed in more than half of its runs",
        "only first   questions only the first ablation of the pair gets right (b)",
        "only second  questions only the second ablation of the pair gets right (c)",
        "p            exact two-sided McNemar test: is b versus c different from a fair coin?",
        "p (Holm)     p adjusted for testing every pair of this matrix",
        "",
    ])


# ---- mcnemar.png ----

def plot(comparison, path):
    """One row per pair: the questions only the first gets right to the left, only the second to the right."""
    colors = {name: SERIES[i] for i, name in enumerate(sorted(a["name"] for a in comparison["accuracy"]))}
    pairs = comparison["pairs"]
    fig, ax = plt.subplots(figsize=(10, 0.6 * len(pairs) + 2.2))
    for y, pair in enumerate(reversed(pairs)):
        for count, name, direction in [(pair["only_first"], pair["first"], -1), (pair["only_second"], pair["second"], 1)]:
            ax.barh(y, direction * count, height=0.5, color=colors[name], edgecolor=SURFACE, linewidth=1)
            ax.text(direction * count + direction * 0.4, y, str(count), ha="left" if direction > 0 else "right",
                    va="center", fontsize=9, color=TEXT)
        verdict = "*" if pair["p_holm"] < comparison["alpha"] else ""
        p_holm = p_text(pair["p_holm"])
        ax.text(1.02, y, f"p {p_holm if p_holm.startswith('<') else '= ' + p_holm}{verdict}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=9, color=TEXT)

    ax.axvline(0, color=TEXT_MUTED, linewidth=1)
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([f"{p['first']}\nvs {p['second']}" for p in reversed(pairs)], fontsize=8)
    limit = max(max(p["only_first"], p["only_second"]) for p in pairs) + 4
    ax.set_xlim(-limit, limit)
    ax.set_xticks([t for t in ax.get_xticks() if -limit <= t <= limit])
    ax.set_xticklabels([str(abs(int(t))) for t in ax.get_xticks()])
    ax.set_xlabel("Questions only one of the two gets right (majority vote)")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_title("Where two ablations disagree", pad=22)
    ax.text(0, 1.015, f"Bar colour = the ablation that gets those questions right · p is Holm-adjusted, * = below {comparison['alpha']}",
            transform=ax.transAxes, fontsize=8, color=TEXT_MUTED, va="bottom")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in colors.values()]
    ax.legend(handles, list(colors), loc="upper left", bbox_to_anchor=(1.18, 1), fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    matrix_dir = results.find_matrix(sys.argv[1])
    ablations, _ = results.load_runs(matrix_dir)
    if len(ablations) < 2:
        sys.exit(f"McNemar needs at least two ablations with complete runs in {matrix_dir}")

    comparison = compare_all({name: majority_vote(runs) for name, runs in ablations.items()})
    text = render(matrix_dir, comparison, {name: len(runs) for name, runs in ablations.items()})
    (matrix_dir / "mcnemar.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    (matrix_dir / "mcnemar.txt").write_text(text, encoding="utf-8")
    print(text)
    plot(comparison, matrix_dir / "mcnemar.png")


if __name__ == "__main__":
    main()
