"""NumPy port of the archived author CMMF1--17 formulas (M=2).

Branch order and singular points follow vendor/CMMF exactly. Native coordinates.
Do not use atan2: it changes the author's 0/0 behavior at singular points.
"""
import numpy as np

def evaluate(points, problem):
    z = np.asarray(points, dtype=float)
    if z.ndim != 2 or z.shape[1] < 2 or problem not in range(1, 18):
        raise ValueError('Expected an N x D array, D>=2, CMMF index 1..17')
    x, y = (z[:, 0], z[:, 1])
    n = len(z)
    r = x * x + y * y
    eps = np.finfo(float).eps
    c = np.zeros((n, 6))
    tail = z[:, 2:] - 0.2
    if problem == 2:
        h = (100 * (tail[:, :-1] ** 2 - tail[:, 1:]) ** 2 + tail[:, :-1] ** 2).sum(1)
    elif problem in [3, 4, 7, 8, 9, 14, 15, 16, 17] and z.shape[1] > 2:
        h = 20 - 20 * np.exp(-0.2 * np.sqrt(np.mean(tail ** 2, axis=1))) + np.exp(1) - np.exp(np.mean(np.cos(2 * np.pi * tail), axis=1))
    else:
        h = (tail ** 2).sum(1)

    def angle(num, den):
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            return 2 / np.pi * np.arctan(num / den)
    t = angle(abs(y), abs(x))
    t = np.where(x == 0, 1, t)
    convex = False
    linear = False
    if problem == 1:
        a = np.where(x <= 0, x + 1, x)
        r = a * a + y * y
        t = angle(np.sqrt(y * y), a)
        penalty = (0.98 - r) ** 2
        linear = True
        inside = r <= 0.36
        c[inside, 0] = r[inside] - 0.36
        c[inside, 1] = 0.04 - r[inside]
        for k in np.flatnonzero(~inside):
            if x[k] < 0 and y[k] > 0:
                c[k, 2:6] = [0.25 - t[k] if t[k] <= 0.5 else 0.75 - t[k], r[k] - 1, 0.96 - r[k], 0]
            elif x[k] < 0 and y[k] < 0:
                c[k, 2:6] = [t[k] - 0.25, 0.96 - r[k], r[k] - 1, 0] if t[k] <= 0.5 else [0.5 - t[k], t[k] - 0.75, 0.96 - r[k], r[k] - 1]
            elif x[k] >= 0 and y[k] >= 0:
                c[k, 2:6] = [-t[k], t[k] - 0.25, 0.96 - r[k], r[k] - 1] if t[k] <= 0.5 else [0.5 - t[k], t[k] - 0.75, 0.96 - r[k], r[k] - 1]
            else:
                c[k, 2:6] = [0.25 - t[k] if t[k] <= 0.5 else 0.75 - t[k], r[k] - 1, 0.96 - r[k], 0]
    elif problem == 2:
        t = angle(np.sqrt(y * y), abs(x))
        penalty = (np.where(x < 0, 1 / 16, 0.25) - x * x - 0.25 * y * y) ** 2
        for k in range(n):
            if x[k] < 0:
                c[k, :3] = [-r[k] - 0.04, r[k] - 0.25, t[k] - 0.5 if y[k] >= 0 else 0.5 - t[k]]
            elif y[k] >= 0:
                c[k, :3] = [0.5 - t[k], 0.36 - r[k], r[k] - 1]
            else:
                c[k, :3] = [t[k] - 0.5, 0.16 - r[k], r[k] - 0.49]
    elif problem in [3, 7, 14]:
        t = np.where(x > -0.5, angle(abs(y), abs(x)), np.where(x == -0.5, 1, angle(abs(y), abs(x + 0.5))))
        convex = problem != 14
        if problem == 3:
            penalty = (np.where(x < 0, -0.96, 0.81) - x - y) ** 2
            for k in range(n):
                if x[k] < 0 and y[k] >= 0:
                    c[k, :3] = [-r[k], r[k] - 0.25, 0]
                elif x[k] <= 0 and y[k] <= 0:
                    c[k, :3] = [x[k] + y[k] + 0.9, -x[k] - y[k] - 1, x[k] + 0.5]
                elif x[k] >= 0 and y[k] >= 0:
                    c[k, :3] = [0.5 - t[k], x[k] + y[k] - 1, -x[k] - y[k] + 0.64]
                else:
                    c[k, :3] = [-r[k], r[k] - 0.36, 0]
        else:
            penalty = np.where(x > -0.5, ((0.96 if problem == 7 else 0.64) - x * x - y * y) ** 2, (0.25 - (x + 0.5) ** 2 - y * y) ** 2)
            c[:, 0] = x * y + eps
            if problem == 7:
                c[:, 1:4] = np.c_[0.5 - r, r - 1, abs(y) - abs(x)]
            else:
                left = x <= 0
                c[left, 1:5] = np.c_[0.0361 - (x[left] + 0.5) ** 2 - y[left] ** 2, -0.04 + (x[left] + 0.5) ** 2 + y[left] ** 2, x[left] + 0.5, x[left] + 0.5 + y[left]]
                c[~left, 1:5] = np.c_[abs(y[~left]) - abs(x[~left]), 0.85 - r[~left], r[~left] - 0.86, np.zeros(sum(~left))]
    elif problem in [4, 15]:
        a = np.where(x < 0, x + 1, x)
        t = np.where((x == 0) | (x == -1), 1, angle(abs(y), a))
        rad = a * a + y * y
        convex = problem == 4
        penalty = ((0.96 if problem == 4 else 1) - a * a - y * y) ** 2
        if problem == 4:
            c[:, :3] = np.c_[-y, rad - np.where(rad <= 0.49, 0.36, 1), np.where(rad <= 0.49, 0.04, 0.64) - rad]
        else:
            c[:, :4] = np.c_[t - 2 / 3, 1 / 3 - t, a * a + 4 * y * y - 1, -a * a - 3 * y * y + 0.75]
    elif problem == 5:
        linear = True
        penalty = (0.64 - r) ** 2
        c[:, 0] = -x * y + eps
        for k in range(n):
            if x[k] <= 0 and y[k] <= 0:
                c[k, 1:5] = [t[k] - 0.25, -t[k], r[k] - 0.81, 0.49 - r[k]] if t[k] <= 0.5 else [t[k] - 1, 0.75 - t[k], r[k] - 0.81, 0.49 - r[k]]
            elif x[k] >= 0 and y[k] >= 0:
                c[k, 1:5] = [-t[k], t[k] - 0.25, 0.5 - x[k] - y[k], x[k] + y[k] - 1.5] if t[k] <= 0.5 else [0.75 - t[k], t[k] - 1, 0.5 - x[k] - y[k], x[k] + y[k] - 1.5]
    elif problem == 6:
        penalty = (1 / 16 - 0.25 * x * x - y * y) ** 2
        c[:, :4] = np.c_[t - 2 / 3, 1 / 3 - t, 1 / 25 - 0.25 * x * x - y * y, 0.25 * x * x + y * y - 1 / 9]
    elif problem in [8, 9]:
        t = np.where(x == 1, 1, angle(y, abs(x - 1)))
        convex = problem == 8
        residual = np.where(x > 1, 4 - 4 * (2 - x) ** 2 - (2 - y) ** 2, 4 - 4 * (1 - x) ** 2 - y * y)
        penalty = residual ** 2
        c[:, :2] = np.c_[t - 2 / 3, 1 / 3 - t]
        if problem == 9:
            c[:, 2:4] = np.c_[residual - 0.04, -residual - 0.04]
    elif problem == 10:
        a = np.where(x < 0, x + 1, x)
        b = np.where(y < 0, y + 1, y)
        t = angle(np.where((x > 0) & (y <= 0), y + 1, b), a)
        t = np.where((x == 0) | (x == -1), 1, t)
        linear = True
        penalty = (0.4 - a * a - b * b) ** 2
        for k in range(n):
            if y[k] >= 0:
                c[k, :4] = [(-x[k] * y[k] if x[k] >= 0 else x[k] * y[k]) + eps, 1 - a[k] ** 2 - 4 * y[k] ** 2, 4 * a[k] ** 2 + y[k] ** 2 - 1, 0.75 - t[k]]
            else:
                c[k, :4] = [(-x[k] * y[k] if x[k] < 0 else x[k] * y[k]) + eps, a[k] ** 2 + b[k] ** 2 - 0.44, -a[k] ** 2 - b[k] ** 2 + 0.36, t[k] - 0.25]
    elif problem == 11:
        a = np.where(x < 0, x + 1, x)
        t = np.where((x == 0) | (x == -1), 1, angle(abs(y), a))
        convex = True
        penalty = np.where(x >= 0, (0.97 - x - y) ** 2, (0.25 - (x + 1) ** 2 - 6 * y * y) ** 2)
        rad = a * a + y * y
        c[:, 0] = -y + eps
        c[:, 1] = np.where(y >= a, 2 / 3 - t, t - 1 / 3)
        c[:, 2] = np.where(rad <= 0.25, 0.25 - a * a - 9 * y * y, 0.96 - a - y)
        c[:, 3] = np.where(rad <= 0.25, a * a + 4 * y * y - 0.25, a + y - 0.98)
    elif problem == 12:
        convex = True
        penalty = (1 - x * x - 4 * y * y) ** 2
        for k in range(n):
            a, b, v = (x[k], y[k], t[k])
            if a >= 0 and b >= 0:
                c[k, :4] = [0.5 - v, v - 2 / 3, a * a + b * b - 1, 0]
            elif a < 0 and b >= 0:
                c[k, :4] = [v - 0.5, 1 / 3 - v, a * a + 3 * b * b - 1, -a * a - 5 * b * b + 1]
            elif a < 0 and b < 0:
                c[k, :4] = [v - 0.5, 1 / 3 - v, -a * a - 4 * b * b + 1 - 0.04, a * a + 4 * b * b - 1 - 0.04]
            else:
                c[k, :4] = [0.5 - v, v - 2 / 3, -a * a - 4 * (b - 0.04) ** 2 + 1, a * a + 4 * (b + 0.04) ** 2 - 1]
    elif problem == 13:
        linear = True
        target = np.where(x >= 0, np.where(y >= 0, 0.64, 0.09), np.where(y >= 0, 0.36, 0.64))
        penalty = (target - r) ** 2
        for k in range(n):
            a, b, v = (x[k], y[k], t[k])
            if a < 0 and b < 0:
                c[k, :4] = [v - 0.25, -v, r[k] - 0.66, 0.62 - r[k]]
            elif a >= 0 and b >= 0:
                c[k, :4] = [0.75 - v, v - 1, 0.3 - a - b, r[k] - 0.09]
            elif a < 0 and b >= 0:
                c[k, :4] = [0.75 - v, v - 1, 0.91 - r[k], r[k] - 1]
            else:
                c[k, :4] = [v - 0.25, -v, 0.3 - a + b, a * a + 0.25 * b * b - 0.09]
    elif problem == 16:
        t = np.where((x == 0) | (x == -2), 1, np.where((x < 0) & (y > 0), angle(2 - y, x + 2), angle(abs(y), abs(x))))
        penalty = np.where(x >= 0, (1 - x * x - y * y) ** 2, np.where(y > 0, (1 - (2 + x) ** 2 - (2 - y) ** 2) ** 2, (4 - x * x - y * y) ** 2))
        bound = 2 / np.pi * np.arctan(45 / 28)
        for k in range(n):
            a, b, v = (x[k], y[k], t[k])
            if a >= 0 and b >= 0:
                c[k, :3] = [3.24 * a * a + b * b - 3.24, -1.8 * (a - 1) - b, 0]
            elif a < 0 and b >= 0:
                c[k, :3] = [-1.8 * (1 + a) + b - 2, -(-1.8 * (1 + a) + b - 1.98), bound - v]
            elif a < 0 and b < 0:
                c[k, :3] = [v - bound, a * a + b * b - 4, -a * a - b * b + 3.98]
            else:
                c[k, :3] = [v - bound, a * a + b * b - 0.81, 0]
    elif problem == 17:
        a = np.where(x < 0, x + 1, np.where(y < 0, 1 - x, x))
        b = np.where(x < 0, np.where(y >= 0, 1 - y, y + 1), np.where(y < 0, y + 1, y))
        t = np.where((x == 0) | (x == 1) | (x == -1), 1, angle(b, a))
        linear = True
        penalty = (1 - a * a - b * b) ** 2
        for k in range(n):
            u, v = (x[k], y[k])
            if u >= 0 and v >= 0:
                c[k, :2] = [-v + np.sqrt(8) * u ** 4, v - np.sqrt(4) * u ** 3]
            elif u < 0 and v >= 0:
                c[k, :2] = [-np.sqrt(4) * (1 + u) ** 3 + 1 - v, v + np.sqrt(8) * (1 + u) ** 4 - 1]
            elif u < 0 and v < 0:
                c[k, :2] = [-v - 1 + ((u + 1) / np.sqrt(4)) ** (1 / 3), v + 1 - ((u + 1) / np.sqrt(8)) ** (1 / 4)]
            else:
                c[k, :2] = [-v - 1 + ((1 - u) / np.sqrt(4)) ** (1 / 3), v + 1 - ((1 - u) / np.sqrt(8)) ** (1 / 4)]
    g = np.c_[1 - t, t] if linear else np.c_[np.cos(np.pi / 2 * t), np.sin(np.pi / 2 * t)]
    if convex:
        g = 1 - g
    return (g * (1 + penalty + h)[:, None], np.maximum(c, 0).sum(1))
