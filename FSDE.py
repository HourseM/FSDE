"""FSDE for normalized two-dimensional, biobjective minimization."""
import time
import numpy as np
from scipy.stats import qmc
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor
from channels import repair_candidates, outside_support, expansion_candidates
from surrogates import feasibility
VARIANTS = {'FSDE': 'max_discover_expand', 'FSDE-D': 'max_discover_one', 'FSDE-E': 'max_expand_one', 'FSDE-Base': 'max'}

def output_indices(x, f, cv):
    rem = np.flatnonzero(cv <= 1e-12)
    chosen = []
    while len(rem) and len(chosen) < 100:
        ff = f[rem]
        dom = (ff[:, None, :] <= ff[None, :, :]).all(2) & (ff[:, None, :] < ff[None, :, :]).any(2)
        front = rem[~dom.any(0)]
        need = 100 - len(chosen)
        if len(front) <= need:
            chosen.extend(front.tolist())
        else:
            take = [int(front[np.argmin(f[front].sum(1))])]
            while len(take) < need:
                others = np.setdiff1d(front, take)
                dist = cdist(x[others], x[chosen + take]).min(1)
                take.append(int(others[np.argmax(dist)]))
            chosen.extend(take)
        rem = np.setdiff1d(rem, front)
    return np.array(chosen, int)

def minimize(evaluate, seed=572522675, variant='FSDE', budget=500):
    """evaluate(U) returns objectives (n,2) and nonnegative violations (n,) for U in [0,1]^2."""
    if budget < 100 or (budget - 100) % 20:
        raise ValueError('Budget must be 100 + k*20')
    method = VARIANTS[variant]
    rng = np.random.default_rng(seed)
    x = qmc.LatinHypercube(2, seed=seed).random(100)
    f, cv = evaluate(x)
    lam = 0.0
    trace = []
    tic = time.perf_counter()
    parent_history = []
    scout_anchors = []
    scout_positions = []
    expand_anchors = []
    expand_positions = []
    role_history = []
    pick_history = []
    for step in range((budget - 100) // 20):
        reg = ExtraTreesRegressor(32, min_samples_leaf=3, random_state=seed + step, n_jobs=1).fit(x, f)
        candidates = rng.random((256, 2))
        order = np.argsort(f.sum(1) + 10 * (cv > 1e-12))
        parents = x[order[:min(100, len(x))]]
        draw = rng.integers(len(parents), size=128)
        noise = rng.normal(0, 0.08, (128, 2))
        parent_ids = order[:min(100, len(x))][draw].copy()
        parent_history.append(parent_ids)
        candidates[128:] = np.clip(x[parent_ids] + noise, 0, 1)
        anchors = np.full(8, -1, int)
        positions = np.full(8, -1, int)
        eanchors = np.full(4, -1, int)
        epositions = np.full(4, -1, int)
        if method in ['max_discover_one', 'max_discover_expand']:
            proposals, anchor_ids = repair_candidates(x, cv, seed, step)
            if len(proposals):
                keep = outside_support(proposals, x[cv <= 1e-12])
                proposals = proposals[keep]
                anchor_ids = anchor_ids[keep]
            if len(proposals):
                proposals = proposals[:4]
                anchor_ids = anchor_ids[:4]
                slots = np.arange(248, 248 + len(proposals))
                candidates[slots] = proposals
                anchors[:len(proposals)] = anchor_ids
                positions[:len(proposals)] = slots
        if method in ['max_expand_one', 'max_discover_expand']:
            proposals, anchor_ids = expansion_candidates(x, f, cv, reg, seed, step)
            if len(proposals):
                slots = np.arange(252, 252 + len(proposals))
                candidates[slots] = proposals
                eanchors[:len(proposals)] = anchor_ids
                epositions[:len(proposals)] = slots
        scout_anchors.append(anchors)
        scout_positions.append(positions)
        expand_anchors.append(eanchors)
        expand_positions.append(epositions)
        fp = reg.predict(candidates)
        scale = np.maximum(np.quantile(f, 0.95, axis=0) - np.quantile(f, 0.05, axis=0), 1e-08)
        ideal = f.min(0)
        z = (fp - ideal) / scale
        p = feasibility(x, f, cv, candidates, fp, scale, ideal, seed, step)
        weights = np.c_[np.linspace(0.05, 0.95, 11), np.linspace(0.95, 0.05, 11)]
        cost = np.max(z[:, None, :] * weights, axis=2) + 0.05 * np.sum(z[:, None, :] * weights, axis=2)
        rank = np.argsort(np.argsort(cost, axis=0, kind='stable'), axis=0, kind='stable').min(1)
        quality = np.exp(-3 * rank / 256)
        feasible = cv <= 1e-12
        if feasible.any():
            dx = cdist(candidates, x[feasible])
            dy = cdist(fp / scale, f[feasible] / scale)
            dx[dy > 0.15] = np.sqrt(2)
            novelty = dx.min(1)
        else:
            novelty = np.full(256, np.sqrt(2))
        picks = list(rng.choice(len(candidates), 4, replace=False))
        roles = np.zeros(20, int)
        if method in ['max_discover_one', 'max_expand_one', 'max_discover_expand']:
            for slot, block, role in [(2, positions, 1), (3, epositions, 2)]:
                others = [j for k, j in enumerate(picks) if k != slot]
                for j in block:
                    if j >= 0 and int(j) not in others:
                        picks[slot] = int(j)
                        roles[slot] = role
                        break
        role_history.append(roles)
        dd = cdist(candidates, candidates)
        df = cdist(fp / scale, fp / scale)
        for j in picks:
            active = df[:, j] <= 0.15
            novelty[active] = np.minimum(novelty[active], dd[active, j])
        for _ in range(16):
            score = p * quality * (0.1 + np.minimum(novelty / 0.2, 1)) - lam * (1 - p)
            score[picks] = -np.inf
            j = int(np.argmax(score))
            picks.append(j)
            active = df[:, j] <= 0.15
            novelty[active] = np.minimum(novelty[active], dd[active, j])
        pick_history.append(picks.copy())
        xx = candidates[picks]
        ff, cc = evaluate(xx)
        trace.append([len(x) + 20, lam, float(np.mean(cc > 1e-12)), float(p[picks].mean())])
        x = np.vstack([x, xx])
        f = np.vstack([f, ff])
        cv = np.r_[cv, cc]
    out = output_indices(x, f, cv)
    assert len(x) == budget
    return dict(x=x, f=f, cv=cv, out=out, trace=np.array(trace), parent_ids=np.array(parent_history), scout_anchor_ids=np.array(scout_anchors), scout_candidate_ids=np.array(scout_positions), expand_anchor_ids=np.array(expand_anchors), expand_candidate_ids=np.array(expand_positions), dedicated_roles=np.array(role_history), picked_candidate_ids=np.array(pick_history), seconds=np.array(time.perf_counter() - tic))
