"""Quasi-random normals: scrambled Sobol points with Brownian-bridge construction.

Sobol points are most uniform in their first coordinates. The Brownian bridge
spends those coordinates on the terminal value and then the successive
midpoints of the path, which carry most of the variance. That keeps the
problem's effective dimension low, which is what makes QMC beat plain Monte
Carlo on path-dependent payoffs.
"""

import warnings

import numpy as np


def _require_scipy():
    try:
        from scipy.special import ndtri
        from scipy.stats import qmc
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "sampler='sobol' needs SciPy: pip install 'mcpricer[qmc]'"
        ) from exc
    return qmc, ndtri


class BrownianBridge:
    """Maps i.i.d. normals to standard-normal Brownian increments, in bridge order.

    Column 0 of the input fixes W(T); column i > 0 fills in the midpoint of
    the widest gap still open. Equally spaced dates, in units of one step.
    """

    def __init__(self, n_steps: int):
        self.n_steps = n = n_steps
        t = np.arange(1, n + 1, dtype=float)
        filled = np.zeros(n, dtype=bool)
        filled[n - 1] = True
        self.point = np.empty(n, dtype=int)
        self.left = np.full(n, -1, dtype=int)
        self.right = np.empty(n, dtype=int)
        self.w_left = np.zeros(n)
        self.w_right = np.zeros(n)
        self.std = np.empty(n)
        self.point[0], self.right[0], self.std[0] = n - 1, n - 1, np.sqrt(t[-1])

        j = 0
        for i in range(1, n):
            while filled[j]:
                j += 1
            k = j
            while not filled[k]:
                k += 1
            # Open gap: dates j..k-1, between the known point j-1 (or 0) and k.
            mid = j + ((k - 1 - j) >> 1)
            filled[mid] = True
            t_left = t[j - 1] if j > 0 else 0.0
            span = t[k] - t_left
            self.point[i], self.left[i], self.right[i] = mid, j - 1, k
            self.w_left[i] = (t[k] - t[mid]) / span
            self.w_right[i] = (t[mid] - t_left) / span
            self.std[i] = np.sqrt((t[mid] - t_left) * (t[k] - t[mid]) / span)
            j = k + 1
            if j >= n:
                j = 0

    def increments(self, z: np.ndarray) -> np.ndarray:
        n = self.n_steps
        if n == 1:
            return z
        # Work date-major so every row operation is contiguous.
        zt = np.ascontiguousarray(z.T)
        w = np.empty_like(zt)
        np.multiply(zt[0], self.std[0], out=w[n - 1])
        for i in range(1, n):
            p, l, r = self.point[i], self.left[i], self.right[i]
            row = w[p]
            np.multiply(zt[i], self.std[i], out=row)
            row += self.w_right[i] * w[r]
            if l >= 0:
                row += self.w_left[i] * w[l]
        w[1:] -= w[:-1].copy()
        return w.T


class SobolNormals:
    """One independently scrambled Sobol stream, returned as path increments."""

    def __init__(self, n_steps: int, seed):
        qmc, self._ndtri = _require_scipy()
        self._engine = qmc.Sobol(d=n_steps, scramble=True, seed=seed)
        self._bridge = BrownianBridge(n_steps)

    def __call__(self, n: int) -> np.ndarray:
        with warnings.catch_warnings():
            # Balance is best at powers of two; other sizes are still valid.
            warnings.simplefilter("ignore", UserWarning)
            u = self._engine.random(n)
        u = np.clip(u, 2.0**-60, 1.0 - 2.0**-53)
        return self._bridge.increments(self._ndtri(u))
