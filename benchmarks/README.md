# Benchmarks and optional reference data

The Python evaluators implement the benchmark equations in physical coordinates. The search uses no reference labels. To score a new run, supply the matching unresampled reference arrays as a MATLAB v7 or NumPy NPZ file with keys PS and PF. Each array has two columns. Their row counts may differ.

## CMMF

J. Liang et al., [Multiobjective differential evolution with speciation for constrained multimodal multiobjective optimization](https://doi.org/10.1109/TEVC.2022.3194253). Obtain CMMF.zip from the [authors' repository](https://github.com/linhongyuayu/CMMODE). The archive used for the study has SHA-256 a0cfb26da4fad304c37d2e3cdee2b94541d7a770b780e11fd30d7af104a8c0e7. Copy the corresponding MAT file from Reference_PSPF_data into a local references directory.

```bash
python run.py --problem CMMF14 --reference references/CMMF14_Reference_PSPF_data.mat --output outputs/scored
```

For the default seed, expect IGDx ≈ 0.03419, PSP ≈ 25.99, and HV ≈ 0.30747. Numerical differences can occur across platforms.

## CMMOP

F. Ming et al., [Constrained multimodal multi-objective optimization: Test problem construction and algorithm design](https://doi.org/10.1016/j.swevo.2022.101209). Obtain [CMMOP-code.zip](https://github.com/wenyin2026/wenyingong/blob/606817b091ef0ba62d1b499930fc9c4d3b4ed754/Software/CMMOP-code.zip) and PlatEMO 4.16. The study archive has SHA-256 79f4df8d0e653621d41dea08e513546e2f85afc127d03d4ca7c799b25855eaf8. In MATLAB from the FSDE root, replace the first two example paths with absolute paths. The second directory must contain CMMOP1.m.

```matlab
addpath('benchmarks')
export_cmmop('/path/to/PlatEMO','/path/to/CMMOP/CMMOP',fullfile(pwd,'references'))
```

The helper calls GetOptimum(2000) and CalObj for the 12 two-variable instances. Use the official samples directly.

```bash
python run.py --problem CMMOP2 --seed 755102319 --reference references/CMMOP2.mat --output outputs/scored
```

The supplied settings include the study's HV reference points. Upstream authors retain rights to their implementations and data. Their original archives are not bundled.
