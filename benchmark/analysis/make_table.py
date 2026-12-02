import json
import glob
import os
from statistics import mean

ROOT = "results"  # folder containing tune_s050_c000_k10/, tune_s050_c000_k25/, ...


def metrics(path):
    d = json.load(open(path, encoding="utf-8"))
    r, s, q = d["run"], d["summary"], d["questions"]
    n = s["questions"]

    reuse = [x for x in q if x["outcome"]["path"] == "cache_reuse"]
    reuse_wrong = [x for x in reuse if not x["outcome"]["correct"]]

    jev_tokens = 0
    for x in q:
        jev = x["cache"].get("jev") or {}
        jev_tokens += (jev.get("input_tokens") or 0) + (jev.get("output_tokens") or 0)

    return {
        "s": r["config"]["similarity_threshold"],
        "c": r["config"]["jev_min_confidence"],
        "k": r["config"]["candidate_limit"],
        "cached_pct": 100 * len(reuse) / n,
        "incorrect": n - s["correct"],
        # None when nothing was reused, so it is skipped when averaging
        "prec": 100 * (len(reuse) - len(reuse_wrong)) / len(reuse) if reuse else None,
        "acc": 100 * s["correct"] / n,
        "tokens": s["all_tokens"] + jev_tokens,
        "time": r["total_ms"] / 1000,
    }


def avg(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


rows = []
for folder in sorted(glob.glob(os.path.join(ROOT, "tune_*"))):
    files = sorted(glob.glob(os.path.join(folder, "run-*.json")))
    if not files:
        continue
    runs = [metrics(f) for f in files]
    rows.append({
        "s": runs[0]["s"], "c": runs[0]["c"], "k": runs[0]["k"],
        "n_runs": len(runs),
        **{key: avg([m[key] for m in runs])
           for key in ("cached_pct", "incorrect", "prec", "acc", "tokens", "time")},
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
        f'{fmt(r["tokens"], ",.0f").replace(",", "{,}")} & '
        f'{fmt(r["time"], ".1f")} \\\\'
    )

print("\n".join(lines))

# Sanity check: warn if a configuration does not have exactly 2 runs
for r in rows:
    if r["n_runs"] != 2:
        print(f'% WARNING: s={r["s"]} c={r["c"]} k={r["k"]} has {r["n_runs"]} run(s)')