"""Author-space IGD/CR/PSP and exact two-objective HV; no reference resampling."""
import numpy as np
from scipy.spatial import cKDTree

def igd(obtained, reference):
    if not len(obtained):
        return float('inf')
    return float(cKDTree(obtained).query(reference, k=1)[0].mean())

def cr(obtained, reference):
    if not len(obtained):
        return 0.0
    low, high = (reference.min(0), reference.max(0))
    span = high - low
    overlap = np.maximum(0, np.minimum(obtained.max(0), high) - np.maximum(obtained.min(0), low))
    fraction = np.ones_like(span)
    active = span > 0
    fraction[active] = overlap[active] / span[active]
    return float(np.prod(fraction) ** (1 / reference.shape[1]))

def hv(f, reference):
    reference = np.asarray(reference)
    a = f[(f < reference).all(1)]
    a = a[np.argsort(a[:, 0])]
    last = reference[1]
    total = 0.0
    for x, y in a:
        if y < last:
            total += (reference[0] - x) * (last - y)
            last = y
    return float(total)

def score(ps, pf, reference, meta):
    dx = igd(ps, reference['PS'])
    df = igd(pf, reference['PF'])
    coverage = cr(ps, reference['PS'])
    return {'IGDx': dx, 'IGDf': df, 'CR': coverage, 'PSP': coverage / dx if dx > 0 else float('inf') if coverage else 0.0, 'RPSP': dx / coverage if coverage > 0 else float('inf'), 'HV': hv(pf, meta['hv_reference']), 'feasible_output_count': len(ps)}
