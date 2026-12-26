"""Support-guided discovery and objective-conditioned expansion (Sections 3.3-3.4)."""
import numpy as np
from scipy.spatial.distance import cdist
from surrogates import StableRBF as RBFInterpolator

def repair_candidates(x, cv, seed, step):
    bad = np.flatnonzero(cv > 1e-12)
    good = x[cv <= 1e-12]
    if not len(bad):
        return (np.empty((0, x.shape[1])), np.empty(0, int))
    xx, unique_ids = np.unique(x, axis=0, return_index=True)
    v = cv[unique_ids]
    scale = max(float(np.median(v[v > 1e-12])), 1e-10)
    target = np.log1p(v / scale)
    model = RBFInterpolator(xx, target, neighbors=min(30, len(xx)), smoothing=0.001)
    distance = cdist(x[bad], good).min(1) if len(good) else np.full(len(bad), np.sqrt(x.shape[1]))
    priority = distance / (np.log1p(cv[bad] / scale) + 0.01)
    anchors = []
    penalty = np.ones(len(bad))
    used = np.zeros(len(bad), bool)
    for _ in range(min(8, len(bad))):
        values = priority * penalty
        values[used] = -np.inf
        j = int(np.argmax(values))
        used[j] = True
        anchors.append(int(bad[j]))
        penalty = np.minimum(penalty, np.minimum(np.linalg.norm(x[bad] - x[bad[j]], axis=1) / 0.08, 1))
    extra_rng = np.random.default_rng(np.random.SeedSequence([seed, step, 7100]))
    proposals = []
    valid_anchors = []
    for j in anchors:
        noise = extra_rng.normal(size=(64, x.shape[1]))
        noise[:32] *= 0.02
        noise[32:] *= 0.08
        pool = np.clip(x[j] + noise, 0, 1)
        prediction = model(pool)
        comparison = np.vstack([x, np.array(proposals)]) if proposals else x
        prediction[cdist(pool, comparison).min(1) <= 1e-06] = np.inf
        k = int(np.argmin(prediction))
        if np.isfinite(prediction[k]):
            proposals.append(pool[k])
            valid_anchors.append(j)
    return (np.array(proposals).reshape(-1, x.shape[1]), np.array(valid_anchors, int))

def outside_support(proposals, feasible):
    if not len(feasible):
        return np.ones(len(proposals), bool)
    distance = cdist(proposals, feasible)
    nearest = distance.argmin(1)
    if len(feasible) < 4:
        radius = np.full(len(feasible), 0.08)
    else:
        pair = cdist(feasible, feasible)
        np.fill_diagonal(pair, np.inf)
        radius = 2 * np.partition(pair, 2, axis=1)[:, 2]
    return distance[np.arange(len(proposals)), nearest] > radius[nearest]

def anchor_state(x, f, cv):
    ids = np.flatnonzero(cv <= 1e-12)
    if not len(ids):
        return (ids, np.empty(0), np.empty(0, int), np.empty(0, int), np.empty(0))
    scale = np.maximum(np.quantile(f, 0.95, axis=0) - np.quantile(f, 0.05, axis=0), 1e-08)
    ff = f[ids]
    z = (ff - f.min(0)) / scale
    dominates = (ff[:, None] <= ff[None, :]).all(2) & (ff[:, None] < ff[None, :]).any(2)
    front = ff[~dominates.any(0)]
    gap = np.maximum((ff[:, None] - front[None, :]) / scale, 0).max(2).min(1)
    quality = np.exp(-gap / 0.02)
    context = cdist(ff / scale, ff / scale) <= 0.15
    local = cdist(x[ids], x[ids]) <= 0.08
    context_count = context.sum(1)
    local_count = (context & local).sum(1)
    deficit = context_count / np.maximum(local_count, 1)
    eligible = (local_count <= 3) & (context_count >= 2 * local_count) & (gap <= 0.02)
    priority = np.where(eligible, quality * deficit, 0.0)
    return (ids, priority, local_count, context_count, quality)

def select_anchors(x, f, cv, limit=4):
    ids, priority, local_count, context_count, quality = anchor_state(x, f, cv)
    chosen = []
    remaining = priority.copy()
    penalty = np.ones(len(ids))
    for _ in range(min(limit, len(ids))):
        merit = remaining * penalty
        if not len(merit) or merit.max() <= 0:
            break
        j = int(np.argmax(merit))
        chosen.append(int(ids[j]))
        remaining[j] = 0
        penalty = np.minimum(penalty, np.minimum(np.linalg.norm(x[ids] - x[ids[j]], axis=1) / 0.08, 1))
    return np.array(chosen, int)

def expansion_candidates(x, f, cv, reg, seed, step):
    anchors = select_anchors(x, f, cv)
    if not len(anchors):
        return (np.empty((0, x.shape[1])), anchors)
    xx, unique = np.unique(x, axis=0, return_index=True)
    v = cv[unique]
    bad = v > 1e-12
    model = None
    if bad.any():
        target = np.log1p(v / max(float(np.median(v[bad])), 1e-10))
        model = RBFInterpolator(xx, target, neighbors=min(30, len(xx)), smoothing=0.001)
    scale = np.maximum(np.quantile(f, 0.95, axis=0) - np.quantile(f, 0.05, axis=0), 1e-08)
    good = cv <= 1e-12
    rng = np.random.default_rng(np.random.SeedSequence([seed, step, 7700]))
    proposals = []
    used = []
    for j in anchors:
        delta = rng.normal(0, 0.02, (64, x.shape[1]))
        delta *= np.minimum(1, 0.04 / np.maximum(np.linalg.norm(delta, axis=1), 1e-12))[:, None]
        pool = np.clip(x[j] + delta, 0, 1)
        fp = reg.predict(pool)
        p = np.ones(64) if model is None else np.exp(-np.maximum(model(pool), 0) / 0.1)
        dx = cdist(pool, x[good])
        dy = cdist(fp / scale, f[good] / scale)
        dx[dy > 0.15] = np.sqrt(x.shape[1])
        merit = p * dx.min(1)
        archive = np.vstack([x, np.array(proposals)]) if proposals else x
        merit[cdist(pool, archive).min(1) <= 1e-06] = -np.inf
        merit[((fp - f[j]) / scale > 0.02).all(1)] = -np.inf
        k = int(np.argmax(merit))
        if np.isfinite(merit[k]):
            proposals.append(pool[k])
            used.append(int(j))
    return (np.array(proposals).reshape(-1, x.shape[1]), np.array(used, int))
