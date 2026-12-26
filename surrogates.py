"""Exception-only local RBF recovery; successful original calls are unchanged."""
import numpy as np
from scipy.interpolate import RBFInterpolator as OriginalRBF

class StableRBF:

    def __init__(self, x, y, **kwargs):
        self.x = np.asarray(x)
        self.y = np.asarray(y)
        self.kwargs = kwargs
        self.original = OriginalRBF(x, y, **kwargs)

    def __call__(self, points):
        points = np.asarray(points)
        try:
            return self.original(points)
        except np.linalg.LinAlgError:
            pass
        result = []
        models = {}
        initial = self.kwargs.get('neighbors') or len(self.x)
        for point in points:
            try:
                result.append(self.original(point[None, :])[0])
                continue
            except np.linalg.LinAlgError:
                pass
            solved = False
            for count in sorted(set([min(2 * initial, len(self.x)), min(4 * initial, len(self.x)), len(self.x)])):
                if count <= initial:
                    continue
                try:
                    if count not in models:
                        models[count] = OriginalRBF(self.x, self.y, **{**self.kwargs, 'neighbors': count})
                    value = models[count](point[None, :])[0]
                    if not np.isfinite(value).all():
                        continue
                    result.append(value)
                    solved = True
                    break
                except np.linalg.LinAlgError:
                    continue
            if not solved:
                distance = np.linalg.norm(self.x - point, axis=1)
                ids = np.argsort(distance, kind='stable')[:min(30, len(self.x))]
                if distance[ids[0]] == 0:
                    value = self.y[ids[0]]
                else:
                    weights = (distance[ids[0]] / distance[ids]) ** 2
                    weights /= weights.sum()
                    value = np.tensordot(weights, self.y[ids], axes=(0, 0))
                result.append(value)
        return np.asarray(result)
from sklearn.ensemble import ExtraTreesClassifier
from scipy.special import expit
from scipy.spatial.distance import cdist
RBFInterpolator = StableRBF

def probability(x, f, cv, pool, fp, scale, ideal, seed, step, method):
    good = cv <= 1e-12
    if not good.any():
        return np.zeros(len(pool))
    if good.all():
        return np.ones(len(pool))
    if method == 'base':
        model = ExtraTreesClassifier(32, min_samples_leaf=3, random_state=seed + step, n_jobs=1).fit(x, good)
        return model.predict_proba(pool)[:, list(model.classes_).index(True)]
    xx, ids = np.unique(x, axis=0, return_index=True)
    v = cv[ids]
    g = v <= 1e-12
    if method == 'cv_rbf':
        target = np.log1p(v / max(np.median(v[~g]), 1e-10))
    else:
        dist = cdist(xx, xx)
        opposite = np.where(g[:, None] != g[None, :], dist, np.inf).min(1)
        target = np.where(g, -0.5 * opposite, opposite)
    model = RBFInterpolator(xx, target, neighbors=min(30, len(xx)), smoothing=0.001)
    pred = model(pool)
    return np.exp(-np.maximum(pred, 0) / 0.1) if method == 'cv_rbf' else expit(-pred / 0.02)

def feasibility(x, f, cv, pool, fp, scale, ideal, seed, step):
    parts = [probability(x, f, cv, pool, fp, scale, ideal, seed, step, m) for m in ['base', 'cv_rbf', 'geometry']]
    return np.column_stack(parts).max(1)
