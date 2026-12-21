"""Ламарковский ГА с периодическим уточнением элиты."""
import numpy as np


class Budget:
    def __init__(self, f, bounds, limit):
        self.f, self.limit = f, limit
        self.lo, self.hi = np.asarray(bounds, float).T
        self.best = np.inf
        self.history, self.path = [], []
        self.switches, self.snapshots = [], []

    @property
    def n(self):
        return len(self.history)

    def eval(self, x):
        if self.n >= self.limit:
            raise RuntimeError("Бюджет исчерпан")
        value = float(self.f(x))
        if value < self.best:
            self.best, self.x = value, x.copy()
            self.path.append((self.n + 1, self.x))
        self.history.append(self.best)
        return value


def gradient(b, x, fx, h):
    # У границы используем доступную сторону и уже известное f(x).
    g = np.zeros(2)
    for i in range(2):
        left, right = x.copy(), x.copy()
        step = min(h, (b.hi[i] - b.lo[i]) / 2)
        if x[i] - step >= b.lo[i]:
            left[i] -= step
        if x[i] + step <= b.hi[i]:
            right[i] += step
        if right[i] > left[i]:
            a = fx if left[i] == x[i] else b.eval(left)
            c = fx if right[i] == x[i] else b.eval(right)
            g[i] = (c - a) / (right[i] - left[i])
    return g


def refine(b, x, fx, stop, h):
    """BFGS с проекцией и проверкой Армихо по фактическому смещению."""
    I = np.eye(2)
    H = I
    if b.n + 4 > stop:
        return x, fx
    g = gradient(b, x, fx, h)
    while b.n < stop and np.linalg.norm(g) > 1e-10:
        p = -H @ g
        if g @ (np.clip(x + p, b.lo, b.hi) - x) >= 0:
            p, H = -g, I
        alpha = 1.
        while alpha >= 2**-30 and b.n < stop:
            z = np.clip(x + alpha * p, b.lo, b.hi)
            s = z - x
            slope = g @ s
            if slope < 0:
                fz = b.eval(z)
                if fz < fx and fz <= fx + 1e-4 * slope:
                    break
            alpha *= .5
        else:
            break
        x, fx = z, fz
        if b.n + 4 > stop:
            break
        new = gradient(b, x, fx, h)
        y, g = new - g, new
        sy = s @ y
        if sy > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
            V = I - np.outer(s, y) / sy
            H = V @ H @ V.T + np.outer(s, s) / sy
        else:
            H = I
    return x, fx


def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    if constraints:
        raise ValueError("Вариант 4 поддерживает только прямоугольные границы")
    mode = params.get("mode", "hybrid")
    size = params.get("size", 50)
    period = params.get("period", 10)
    local = params.get("local", 250)
    h = params.get("h", 1e-6)
    if mode not in ("ga", "hybrid", "bfgs") or min(max_nfe, size, period, local, h) <= 0 or size < 2:
        raise ValueError("Проверьте параметры метода")
    b = Budget(f, bounds, max_nfe)
    rng = np.random.default_rng(seed)
    if mode == "bfgs":
        # Независимые старты, пока остаются вычисления.
        while b.n < max_nfe:
            x = rng.uniform(b.lo, b.hi)
            refine(b, x, b.eval(x), max_nfe, h)
    else:
        n = min(size, max_nfe)
        pop = rng.uniform(b.lo, b.hi, (n, 2))
        scores = np.array([b.eval(x) for x in pop])
        b.snapshots.append((b.n, pop.copy()))
        generation = 0
        while b.n < max_nfe:
            generation += 1
            k = min(n - 1, max_nfe - b.n)
            # Два независимых турнира на каждого потомка.
            ids = rng.integers(n, size=(k, 2, 3))
            winners = np.take_along_axis(ids, scores[ids].argmin(2, keepdims=True), 2)
            a, c = pop[winners[:, :, 0]].transpose(1, 0, 2)
            kids = a + rng.uniform(-.5, 1.5, (k, 2)) * (c - a)
            mutate = rng.random((k, 2)) < .1
            kids += mutate * rng.normal(size=(k, 2)) * .05 * (b.hi - b.lo)
            kids = np.clip(kids, b.lo, b.hi)
            replace = scores.argsort()[n-k:]
            pop[replace] = kids
            scores[replace] = [b.eval(x) for x in kids]
            if mode == "hybrid" and generation % period == 0 and b.n + 4 <= max_nfe:
                i = scores.argmin()
                if not b.switches:
                    b.snapshots.append((b.n, pop.copy()))
                b.switches.append(b.n)
                pop[i], scores[i] = refine(b, pop[i], scores[i], min(max_nfe, b.n + local), h)
                b.switches.append(b.n)
                if len(b.switches) == 2:
                    b.snapshots.append((b.n, pop.copy()))
        b.snapshots.append((b.n, pop.copy()))
    return dict(x=b.x, f=b.best, nfe=b.n, history=b.history, path=b.path,
                switches=b.switches, snapshots=b.snapshots)
