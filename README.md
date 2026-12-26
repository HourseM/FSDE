# FSDE

**Feasible-Support-Guided Discovery and Expansion**

Python implementation of *A surrogate-assisted dual-channel sampling framework for expensive constrained multimodal multiobjective optimization*.

[Quick start](#quick-start) · [Method](#method) · [Paper settings](#paper-settings) · [Results](#results) · [Reference data](benchmarks/README.md)

Different designs can achieve nearly identical objective values. When constraints separate those designs into disconnected feasible regions, a search can approach the Pareto front while missing entire branches of the Pareto set. FSDE uses two sampling channels to find new feasible regions and improve coverage within regions it has already reached.

This repository includes the optimizer, three ablations, 29 benchmark instances, and [12,150 archived run scores](results/runs.csv). You can run the optimizer and recompute the paper's native-output statistics with Python alone.

## Quick start

Clone the repository and create a virtual environment with Python 3.12.

```bash
git clone https://github.com/HourseM/FSDE.git
cd FSDE
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install the [pinned dependencies](requirements.txt).

```bash
python -m pip install -r requirements.txt
```

### Run the example from Figure 4

```bash
python run.py
```

The default run uses **CMMF14**, **500 function evaluations (FEs)**, and seed **572522675**. It writes `outputs/CMMF14_500_FSDE_572522675.npz`. The corresponding archived run returned 16 feasible solutions. Floating-point differences across platforms can affect the search trajectory.

To compare the backbone on the same seed or try the independent suite, run

```bash
python run.py --problem CMMF14 --budget 500 --seed 572522675 --variant FSDE-Base
python run.py --problem CMMOP2 --budget 1000 --seed 755102319
```

Each invocation runs one seed. To repeat an existing setting, pass a new directory such as `--output outputs/repeat`. The runner refuses to overwrite an existing archive. Use `python run.py --help` for all options.

### Recompute the statistics without running a search

```bash
python summarize.py
```

This command reads [results/runs.csv](results/runs.csv) and writes 1,620 rows to `outputs/summary.csv`, one per problem, budget, method, and metric. It runs independently of `run.py` and ignores newly generated NPZ files.

## Method

FSDE starts with 100 Latin hypercube samples. In each iteration, it fits surrogate models to the evaluated archive and assembles a shared pool of 256 candidates.

```mermaid
flowchart TD
    A["Evaluated archive"] --> B["Fit objective and feasibility models"]
    B --> C["Discovery: repair distant, low-violation designs"]
    B --> D["Expansion: sample sparse near-front regions"]
    B --> E["Uniform samples and perturbed parents"]
    C --> F["Shared pool of 256 candidates"]
    D --> F
    E --> F
    F --> G["4 exploratory selections and 16 greedy selections"]
    G --> H["Evaluate 20 designs and update the archive"]
    H -->|Budget remains| B
    H -->|Budget exhausted| I["Return up to 100 feasible solutions"]
```

- **Discovery** ranks infeasible anchors by their distance from known feasible samples and their constraint violation. It rejects a repair if it lies inside the local support radius of its nearest feasible neighbor.
- **Expansion** targets near-front anchors with many objective-space peers but few nearby designs in decision space. It rejects local proposals predicted to degrade both objectives beyond the anchor-relative tolerance.
- **Batch selection** lets each channel replace one of four random draws when an eligible proposal is available. Otherwise the original draw stands. The remaining 16 selections use predicted feasibility, objective quality, and decision-space novelty.

The [optimizer](FSDE.py) returns feasible solutions in nondomination layers. If the last layer exceeds the remaining capacity, it selects a diverse subset in normalized decision space.

## Paper settings

The implementation minimizes two objectives over **two decision variables**. Each FE evaluates the objectives and aggregate constraint violation of one design. The [configuration](benchmarks/settings.json) records the 30 study seeds, physical bounds, and hypervolume reference points.

| Suite | Instances | FEs per run | Archived external methods |
| --- | --- | ---: | --- |
| CMMF | 1–17 | 500 | CMMODE |
| CMMF | 1–17 | 1,000 | CMMODE, CMD-CoEA, CMMOCEA, C-TAEA, DN-NSGA-II, CCMO |
| CMMF | 1–17 | 2,000 | CMMODE, CMD-CoEA |
| CMMOP | 1–10, 13, 14 | 1,000 | None |

All four variants use the same backbone, batch size, and output rule.

| `--variant` | Discovery | Expansion |
| --- | :---: | :---: |
| `FSDE` (default) | Yes | Yes |
| `FSDE-D` | Yes | No |
| `FSDE-E` | No | Yes |
| `FSDE-Base` | No | No |

## Results

At 1,000 FEs on CMMF, FSDE returned at least one feasible solution in **510 of 510 runs**, compared with **499 of 510** for FSDE-Base. The table reports decision-space inverted generational distance (IGDx) under each method's **native output rule**. Lower IGDx indicates better coverage of the reference Pareto set.

| Comparator | FSDE wins | No significant difference | FSDE losses |
| --- | ---: | ---: | ---: |
| FSDE-Base | 4 | 13 | 0 |
| FSDE-D | 3 | 14 | 0 |
| FSDE-E | 2 | 14 | 1 |
| CMMODE | 13 | 4 | 0 |
| CMD-CoEA | 14 | 3 | 0 |
| CMMOCEA | 14 | 2 | 1 |
| C-TAEA | 17 | 0 | 0 |
| DN-NSGA-II | 16 | 1 | 0 |
| CCMO | 17 | 0 | 0 |

Results depend on the suite and evaluation budget. On the 12 independent CMMOP instances, no IGDx difference between FSDE and FSDE-Base reached significance after Holm correction. At 2,000 FEs on CMMF, FSDE recorded 8 wins, 8 nonsignificant differences, and 1 loss against CMMODE on IGDx.

<details>
<summary>Statistical tests and archive coverage</summary>

[The summary script](summarize.py) reports each method's mean, sample standard deviation, and number of empty outputs. The fields `fsde_result` and `fsde_win_probability` use FSDE's perspective. Ties count as half a win. Empty outputs contribute infinite IGDx and IGDf and zero PSP and HV. Undefined standard deviations are left blank.

Internal comparisons use paired Wilcoxon signed-rank tests. External comparisons use two-sided Mann–Whitney U tests. Holm correction is applied separately for each comparator and metric at a significance level of 0.05. The CMMF families contain 17 tests at 500 FEs, 34 across 1,000 and 2,000 FEs for methods evaluated at both budgets, or 17 for methods evaluated only at 1,000 FEs. Each CMMOP family contains 12 tests.

The archive covers the native-output results in Tables 4, 5, 7, and 8 and Supplementary Tables S1–S4. External solver implementations, full study trajectories, runtime logs, and the unified output-selection analysis require separate resources.

</details>

## Inspect and score a run

```python
import numpy as np

with np.load("outputs/CMMF14_500_FSDE_572522675.npz") as run:
    print("Evaluated designs:", len(run["x"]))
    print("Selected feasible designs:", len(run["out"]))
    print("First three designs:", run["ps"][:3])
    print("Their objectives:", run["pf"][:3])
```

| NPZ fields | Meaning |
| --- | --- |
| `x`, `x_native` | Full decision history in normalized and physical coordinates |
| `f`, `cv` | Objective vectors and aggregate constraint violations |
| `out`, `ps`, `pf` | Selected archive indices, physical designs, and objective vectors |
| `dedicated_roles` | Conditional slots per batch. Codes 1 and 2 indicate discovery and expansion. Code 0 indicates any other selection. |
| `picked_candidate_ids`, `scout_candidate_ids`, `expand_candidate_ids` | Indices within each candidate pool |
| `parent_ids`, `scout_anchor_ids`, `expand_anchor_ids` | Indices in the evaluated archive. A value of −1 marks an unused entry. |

To score a new run, follow the [reference data instructions](benchmarks/README.md). Supply the matching original Pareto set (`PS`) and Pareto front (`PF`) as two-column arrays in a MATLAB v7 MAT or NumPy NPZ file. The search itself uses no reference labels.

```bash
python run.py --problem CMMF14 --reference references/CMMF14_Reference_PSPF_data.mat --output outputs/scored
```

For the archived default run, IGDx was 0.03419, PSP was 25.98516, and HV was 0.30747.

## Use your own evaluator

Import `minimize` from [FSDE.py](FSDE.py) and call `result = minimize(evaluate, seed=572522675, variant="FSDE", budget=500)`. The callback receives an `(n, 2)` array of normalized designs in the unit square. Convert these to physical coordinates inside the callback and return two arrays.

| Return value | Shape | Contract |
| --- | --- | --- |
| `f` | `(n, 2)` | Two finite objective values per design, both minimized |
| `cv` | `(n,)` | Nonnegative aggregate violation. A design is feasible when `cv <= 1e-12`. |

The Python API accepts budgets of the form `100 + 20k` for nonnegative integer `k`. Use `result["x"][result["out"]]` for the selected normalized designs. [run.py](run.py) shows the coordinate conversion and how to add physical outputs.

## Repository guide

| File | Purpose |
| --- | --- |
| [FSDE.py](FSDE.py) | Optimization loop, batch selection, and final output (Algorithm 1) |
| [channels.py](channels.py) | Discovery and expansion (Sections 3.3–3.4) |
| [surrogates.py](surrogates.py) | Composite feasibility estimates and numerical recovery for local RBF models |
| [benchmarks/](benchmarks/) | CMMF and CMMOP evaluators, study settings, and optional MATLAB reference export |
| [metrics.py](metrics.py) | IGDx, IGDf, cover rate, Pareto set proximity, and hypervolume |
| [summarize.py](summarize.py) | Statistical comparisons from the archived scores |

## License

The repository uses the [Apache License 2.0](LICENSE). See [Benchmarks and optional reference data](benchmarks/README.md) for the original benchmark papers, upstream implementations, and reference data sources.
