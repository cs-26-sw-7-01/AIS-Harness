import json
import glob
import os
import sys
from statistics import mean

ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),  # benchmark/analysis
    "..", "results", "2026-12-02_12-25-51",
)


def metrics(path):
    d = json.load(open(path, encoding="utf-8"))
    r, s, q = d["run"], d["summary"], d["questions"]
    n = s["questions"]

    reuse = [x for x in q if x["outcome"]["path"] == "cache_reuse"]
    reuse_wrong = [x for x in reuse if not x["outcome"]["correct"]]

    llm_tokens = 0  # plan generation only
    jev_tokens = 0  # JEV only
    for x in q:
        llm = x.get("llm") or {}
        llm_tokens += (llm.get("input_tokens") or 0) + (llm.get("output_tokens") or 0)

        jev = x["cache"].get("jev") or {}
        jev_tokens += (jev.get("input_tokens") or 0) + (jev.get("output_tokens") or 0)

    # Sanity check: the summary total should equal LLM + JEV.
    # Goes to stderr so it does not pollute the LaTeX output if you redirect stdout.
    if llm_tokens + jev_tokens != s["all_tokens"]:
        print(f"NOTE: {path}: llm+jev={llm_tokens + jev_tokens} "
              f"but summary all_tokens={s['all_tokens']}", file=sys.stderr)

    return {
        "s": r["config"]["similarity_threshold"],
        "c": r["config"]["jev_min_confidence"],
        "k": r["config"]["candidate_limit"],
        "cached_pct": 100 * len(reuse) / n,
        "incorrect": n - s["correct"],
        # None when nothing was reused, so it is skipped when averaging
        "prec": 100 * (len(reuse) - len(reuse_wrong)) / len(reuse) if reuse else None,
        "acc": 100 * s["correct"] / n,
        "llm_tokens": llm_tokens,
        "jev_tokens": jev_tokens,
        "time": r["total_ms"] / 1000,
    }


def avg(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


KEYS = ("cached_pct", "incorrect", "prec", "acc", "llm_tokens", "jev_tokens", "time")

rows = []
for folder in sorted(glob.glob(os.path.join(ROOT, "tune_*"))):
    files = sorted(glob.glob(os.path.join(folder, "run-*", "run-*.json")))
    if not files:
        continue
    runs = [metrics(f) for f in files]
    rows.append({
        "s": runs[0]["s"], "c": runs[0]["c"], "k": runs[0]["k"],
        "n_runs": len(runs),
        **{key: avg([m[key] for m in runs]) for key in KEYS},
    })

rows.sort(key=lambda r: (r["s"], r["c"], r["k"]))


def fmt(v, spec):
    return "--" if v is None else format(v, spec)


lines = []
for r in rows:
    lines.append(
        f'{r["s"]:.2f} & {r["c"]:.2f} & {r["k"]} & '
        f'{fmt(r["cached_pct"], ".1f")} & {fmt(r["incorrect"], ".1f")} & '
        f'{fmt(r["prec"], ".1f")} & {fmt(r["acc"], ".1f")} & '
        f'{fmt(r["llm_tokens"], ",.0f")} & {fmt(r["jev_tokens"], ",.0f")} & '
        f'{fmt(r["time"], ".1f")} \\\\'
    )

print("\n".join(lines))

# Sanity check: warn if a configuration does not have exactly 2 runs
for r in rows:
    if r["n_runs"] != 2:
        print(f'% WARNING: s={r["s"]} c={r["c"]} k={r["k"]} has {r["n_runs"]} run(s)')