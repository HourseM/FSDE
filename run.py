"""Run one formal FSDE setting, optionally scoring with a local reference set."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from threadpoolctl import threadpool_limits
from benchmarks import cmmf, cmmop
from FSDE import minimize, VARIANTS
from metrics import score

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "benchmarks/settings.json").read_text())


def solve(problem, budget, seed, variant):
    meta = CONFIG["problems"][problem]
    lo, hi = np.array(meta["lower"]), np.array(meta["upper"])
    primary = problem.startswith("CMMF")
    formula = cmmf.evaluate if primary else cmmop.evaluate
    number = int(problem[4:] if primary else problem[5:])

    def evaluate(u):
        f, cv = formula(lo + u * (hi - lo), number)
        if not np.isfinite(f).all() or not np.isfinite(cv).all():
            raise ValueError("Nonfinite benchmark output")
        return f, cv

    with threadpool_limits(limits=1):
        data = minimize(evaluate, seed, variant, budget)
    data["x_native"] = lo + data["x"] * (hi - lo)
    data["ps"] = data["x_native"][data["out"]]
    data["pf"] = data["f"][data["out"]]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", default="CMMF14", choices=CONFIG["problems"])
    parser.add_argument("--budget", type=int, choices=[500, 1000, 2000])
    parser.add_argument("--seed", type=int, default=572522675)
    parser.add_argument("--variant", choices=VARIANTS, default="FSDE")
    parser.add_argument("--reference", type=Path, help="MAT or NPZ with PS and PF")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    primary = args.problem.startswith("CMMF")
    budget = args.budget or (500 if primary else 1000)
    if not primary and budget != 1000:
        parser.error("The independent suite uses 1000 evaluations.")
    if not 0 <= args.seed <= 2**32 - 100:
        parser.error("Seed outside the supported range.")
    name = f"{args.problem}_{budget}_{args.variant}_{args.seed}.npz"
    args.output.mkdir(exist_ok=True, parents=True)
    target = args.output / name
    if target.exists():
        parser.error(f"{target} already exists. Select another --output directory.")
    ref = None
    if args.reference:
        path = args.reference
        if path.suffix.lower() == ".mat":
            ref = loadmat(path)
        else:
            with np.load(path, allow_pickle=False) as arrays:
                ref = {k: arrays[k] for k in ("PS", "PF")}
        for key in ("PS", "PF"):
            a = ref[key]
            if a.ndim != 2 or a.shape[1] != 2 or not len(a) or not np.isfinite(a).all():
                parser.error(f"Invalid reference {key}")
    data = solve(args.problem, budget, args.seed, args.variant)
    if ref is not None:
        scores = score(data["ps"], data["pf"], ref, CONFIG["problems"][args.problem])
        print(scores)
        data.update(scores)
    with target.open("xb") as handle:
        np.savez_compressed(handle, **data, problem=args.problem, budget=budget,
                            seed=args.seed, variant=args.variant)
    print(f"{target}: {len(data['out'])} feasible output points")


if __name__ == "__main__":
    main()
