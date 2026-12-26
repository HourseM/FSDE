"""Native CMMOP1-14 equations transcribed from the pinned author MATLAB archive."""
import numpy as np

def bounds(i):
    values = {2: ([0, 0], [1, 2]), 3: ([1, -1], [3, 3]), 4: ([-1, 0], [1, 2]), 5: ([-np.pi, 0], [np.pi, 9]), 6: ([0, 0], [1, 1.5]), 7: ([1, -1], [3, 2]), 11: ([1, -1, -1], [3, 1, 1]), 12: ([-1, 0, 0], [1, 2, 2])}
    assert 1 <= i <= 14
    lo, hi = values.get(i, ([1, -1], [3, 1]))
    return (np.array(lo, float), np.array(hi, float))

def evaluate_constraints(x, i):
    x = np.atleast_2d(np.asarray(x, float))
    lo, hi = bounds(i)
    assert x.shape[1] == len(lo)
    a, b = (x[:, 0], x[:, 1])
    n = len(x)
    t = np.abs(a - 2)
    s = np.sin(6 * np.pi * t + np.pi)
    if i in [1, 9, 10]:
        f1 = t
        f2 = 1 - t + 2 * (b - s) ** 2
    elif i == 2:
        y = b - (b > 1) - np.sqrt(a)
        f1 = a
        f2 = 1 - np.sqrt(a) + 2 * (4 * y * y - 2 * np.cos(20 * y * np.pi / np.sqrt(2)) + 2)
    elif i == 3:
        y = b - 2 * (b > 1) - s
        f1 = t
        f2 = 1 - np.sqrt(t) + 2 * y * y
    elif i in [4, 12]:
        f1 = np.abs(a)
        y = b - (b >= 1) - np.sin(np.pi * f1)
        if i == 4:
            f2 = 1.21 - a * a + 2 * y * y
        else:
            c = x[:, 2]
            y2 = c - (c >= 1) - np.sin(np.pi * f1)
            f2 = 1 - f1 + 2 * y * y + 2 * y2 * y2
    elif i == 5:
        f1 = np.sin(np.abs(a))
        y = b - 4 * (b > 4) - np.sin(np.abs(a)) - np.abs(a)
        f2 = np.sqrt(1 - f1 * f1) + 2 * y * y
    elif i == 6:
        mask = (b <= 0.5) | (b < 1) & (a > 0.25)
        y = b - 0.5 * ~mask - np.sqrt(a)
        f1 = a
        f2 = 1.21 - a * a + 2 * (4 * y * y - 2 * np.cos(20 * y * np.pi / np.sqrt(2)) + 2)
    elif i == 7:
        region = (a <= 7 / 6) | (a > 8 / 6) & (a <= 9 / 6) | (a > 10 / 6) & (a <= 11 / 6) | (a > 13 / 6) & (a <= 14 / 6) | (a > 15 / 6) & (a <= 16 / 6) | (a > 17 / 6)
        mask = (b <= 0) | (b <= 1) & region
        y = b - ~mask - s
        f1 = t
        f2 = 1 - np.sqrt(t) + 2 * y * y
    elif i == 8:
        f1 = t
        f2 = np.sqrt(1 - t * t) + (b - (0.3 * t * t * np.cos(24 * np.pi * t + 4 * np.pi) + 0.6 * t) * s) ** 2
    elif i == 11:
        f1 = t
        f2 = 1 - t + (b - s) ** 2 + (x[:, 2] - s) ** 2
    elif i == 13:
        f1 = t
        g = 1 + 2 * (b - s) ** 2
        f2 = g * (1 - t / g) + 2 * (b - s) ** 2
    elif i == 14:
        f1 = t
        g = 2 - np.exp(-10 * (b - s) ** 2)
        f2 = g * (1 - t / g) + 2 * (b - s) ** 2
    f = np.c_[f1, f2]
    total = f1 + f2
    l = np.sqrt(2) * f2 - np.sqrt(2) * f1
    with np.errstate(divide='ignore', invalid='ignore'):
        if i in [1, 11, 12, 13, 14]:
            g = (total - 1 - 0.6 * np.sin(2 * np.pi * l) ** 8)[:, None]
        elif i == 2:
            g = (np.sqrt(f1) + f2 - 1 - 0.3 * np.sin(3 * np.pi * l) ** 8)[:, None]
        elif i == 3:
            g = (np.sqrt(f1) + f2 - 1 - 0.5 * np.sin(2 * np.pi * l) ** 8)[:, None]
        elif i in [4, 6]:
            h = np.cos(6 * np.arctan(f2 / f1) ** (4 if i == 4 else 5)) ** 10
            g = ((f1 / (1 + 0.15 * h)) ** 2 + (f2 / (1 + 0.75 * h)) ** 2 - 1)[:, None]
        elif i in [5, 8]:
            l1 = np.arctan(f2 / f1)
            l2 = 0.5 * np.pi - 2 * np.abs(l1 - 0.25 * np.pi)
            first = f1 * f1 + f2 * f2 - (1.7 - 0.2 * np.sin(2 * l1)) ** 2
            last = (1 - (0.5 if i == 5 else 0.7) * np.sin(6 * l2 ** 3)) ** 2 - f1 * f1 - f2 * f2
            g = np.c_[first, last] if i == 5 else np.c_[first, np.zeros(n), last]
        elif i == 7:
            g = (np.sqrt(f1) + f2 - 1 - 0.3 * np.sin(2 * np.pi * l) ** 12)[:, None]
        elif i == 9:
            g = np.c_[1 - total, total - 1.1, 1.5 - total, total - 2]
            mask = (g[:, 2] <= 0) & (g[:, 3] <= 0)
            g[mask, 0] = 0
            g[mask, 1] = 0
            mask = (g[:, 0] <= 0) & (g[:, 1] <= 0)
            g[mask, 2] = 0
            g[mask, 3] = 0
        elif i == 10:
            g = np.c_[total - 1.05 - 0.45 * np.sin(0.75 * np.pi * l) ** 6, 0.85 - total + 0.3 * np.sin(0.75 * np.pi * l) ** 2]
    return (f, g)

def evaluate(x, i):
    f, g = evaluate_constraints(x, i)
    return (f, np.maximum(g, 0).sum(1))
