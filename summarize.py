"""Recompute per-problem statistics from published run scores without searches."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

def summarize():
    groups = defaultdict(dict)
    with (Path(__file__).parent / "results/runs.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["problem"], int(row["budget"]), row["method"]
            groups[key][int(row["seed"])] = row
    families = defaultdict(list)
    for (problem, budget, method), runs in groups.items():
        target = groups[problem, budget, "FSDE"]
        assert len(runs) == 30 and runs.keys() == target.keys()
        paired = method.startswith("FSDE")
        family = "CMMOP" if problem.startswith("CMMOP") else ("500" if budget == 500 else "1000-2000")
        for metric in ("IGDx", "PSP", "HV", "IGDf"):
            a, b = (np.array([float(g[s][metric]) for s in sorted(g)]) for g in (target, runs))
            if paired:
                with np.errstate(invalid="ignore"):
                    diff = np.where(a == b, 0, a - b)
                p = wilcoxon(diff, zero_method="wilcox").pvalue if diff.any() else 1.
                x = a
            else:
                p = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic").pvalue
                x = a[:, None]
            wins = x < b if metric in ("IGDx", "IGDf") else x > b
            prob = wins.mean() + .5 * (x == b).mean()
            families[method, metric, family].append(dict(
                problem=problem, budget=budget, method=method, metric=metric,
                mean=b.mean(), sd=b.std(ddof=1) if np.isfinite(b).all() else "",
                empty=sum(int(r["feasible_output_count"]) == 0 for r in runs.values()),
                p_raw=p, fsde_win_probability=prob))
    for rows in families.values():
        adjusted = 0.
        for j, r in enumerate(sorted(rows, key=lambda x: x["p_raw"])):
            adjusted = max(adjusted, min(1., r["p_raw"] * (len(rows) - j)))
            r["p_holm"] = adjusted
            r["fsde_result"] = "ns" if adjusted >= .05 else ("win" if r["fsde_win_probability"] > .5 else "loss")
            if r["method"] == "FSDE":
                for k in ("p_raw", "fsde_win_probability", "p_holm", "fsde_result"):
                    r[k] = ""
            yield r

if __name__ == "__main__":
    rows = list(summarize())
    path = Path("outputs/summary.csv")
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")
