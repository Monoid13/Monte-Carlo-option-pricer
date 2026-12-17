"""Monte Carlo pricing engine."""

import copy
from dataclasses import dataclass
from math import exp, sqrt

import numpy as np

from .analytic import black_scholes_price, geometric_asian_price
from .models import GBM
from .options import AmericanOption, AsianOption, _vanilla

Z_95 = 1.959963984540054
SAMPLERS = ("pseudo", "sobol")


@dataclass(frozen=True)
class PricingResult:
    price: float
    std_error: float
    n_paths: int

    @property
    def conf_int(self) -> tuple:
        """95% confidence interval for the price."""
        half = Z_95 * self.std_error
        return (self.price - half, self.price + half)

    def __str__(self) -> str:
        lo, hi = self.conf_int
        return (
            f"price = {self.price:.6f}  (s.e. {self.std_error:.6f}, "
            f"95% CI [{lo:.6f}, {hi:.6f}], {self.n_paths:,} paths)"
        )


class MonteCarloPricer:
    """Prices options on a GBM underlying by Monte Carlo simulation.

    Parameters
    ----------
    model : GBM
        Underlying dynamics.
    n_paths : int
        Number of simulated paths. Rounded up to even when antithetic=True,
        and to a multiple of the replicate count for the Sobol sampler.
    n_steps : int
        Time steps per path. Path-independent options use a single step
        regardless, since GBM is simulated exactly.
    antithetic : bool
        Pair each normal draw Z with -Z.
    control_variate : bool
        Use a control variate with known expectation: the geometric Asian
        price for arithmetic Asians, the European price for Americans, and
        the discounted terminal spot otherwise.
    seed : int or None
        Seed for reproducibility. A fixed seed also gives common random
        numbers across re-pricings, which is what the bumped Greeks rely on.
    batch_size : int
        Maximum paths held in memory at once (not used for American options,
        whose regression needs every path together).
    lsm_degree : int
        Degree of the Longstaff-Schwartz regression polynomial.
    sampler : {'pseudo', 'sobol'}
        'pseudo' draws i.i.d. normals. 'sobol' uses randomized quasi-Monte
        Carlo: ``qmc_replicates`` independently scrambled Sobol sequences with
        Brownian-bridge path construction. The standard error then comes from
        the spread of the replicate means. Needs SciPy.
    qmc_replicates : int
        Number of independent scramblings for the Sobol sampler.
    """

    def __init__(
        self,
        model: GBM,
        n_paths: int = 100_000,
        n_steps: int = 252,
        antithetic: bool = True,
        control_variate: bool = False,
        seed=None,
        batch_size: int = 50_000,
        lsm_degree: int = 3,
        sampler: str = "pseudo",
        qmc_replicates: int = 16,
    ):
        if n_paths < 2:
            raise ValueError("n_paths must be at least 2")
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1")
        if sampler not in SAMPLERS:
            raise ValueError(f"sampler must be one of {SAMPLERS}, got {sampler!r}")
        if sampler == "sobol":
            if qmc_replicates < 2:
                raise ValueError("qmc_replicates must be at least 2 to estimate an error")
            from .qmc import _require_scipy

            _require_scipy()
        quantum = (2 if antithetic else 1) * (qmc_replicates if sampler == "sobol" else 1)
        self.model = model
        self.n_paths = -(-n_paths // quantum) * quantum
        self.n_steps = n_steps
        self.antithetic = antithetic
        self.control_variate = control_variate
        self.seed = seed
        self.batch_size = max(2, batch_size - batch_size % 2)
        self.lsm_degree = lsm_degree
        self.sampler = sampler
        self.qmc_replicates = qmc_replicates

    def with_model(self, model: GBM) -> "MonteCarloPricer":
        new = copy.copy(self)
        new.model = model
        return new

    def with_seed(self, seed) -> "MonteCarloPricer":
        new = copy.copy(self)
        new.seed = seed
        return new

    def steps_for(self, option) -> int:
        return self.n_steps if option.path_dependent else 1

    # ------------------------------------------------------------------ draws
    def _normals(self, draw, n):
        if self.antithetic:
            half = draw(n // 2)
            # Interleave so rows 2i and 2i+1 are an antithetic pair.
            return np.stack([half, -half], axis=1).reshape(n, half.shape[1])
        return draw(n)

    def _streams(self, steps):
        """Yield (draw function, path count, replicate id) for each stream."""
        if self.sampler == "pseudo":
            rng = np.random.default_rng(self.seed)
            yield (lambda k: rng.standard_normal((k, steps))), self.n_paths, None
            return
        from .qmc import SobolNormals

        per_rep = self.n_paths // self.qmc_replicates
        children = np.random.SeedSequence(self.seed).spawn(self.qmc_replicates)
        for rep, child in enumerate(children):
            yield SobolNormals(steps, np.random.default_rng(child)), per_rep, rep

    def draw_batches(self, steps, batch_size=None):
        """Yield (normals, replicate ids or None) in batches of bounded size."""
        batch_size = batch_size or self.batch_size
        for draw, count, rep in self._streams(steps):
            remaining = count
            while remaining > 0:
                n = min(remaining, batch_size)
                reps = None if rep is None else np.full(n, rep)
                yield self._normals(draw, n), reps
                remaining -= n

    def path_batches(self, option, batch_size=None):
        """Yield (normals, paths, replicate ids or None) for the option's grid."""
        steps = self.steps_for(option)
        for normals, reps in self.draw_batches(steps, batch_size):
            yield normals, self.model.simulate(option.T, steps, normals), reps

    # ------------------------------------------------------------- estimation
    def _pair(self, samples, reps):
        """Average antithetic pairs into independent samples."""
        if not self.antithetic:
            return samples, reps
        return 0.5 * (samples[0::2] + samples[1::2]), (None if reps is None else reps[0::2])

    def estimate(self, samples, reps, paired=False):
        """Mean and standard error of per-path samples, respecting the pairing
        of antithetic draws and the replicate structure of the Sobol sampler."""
        if not paired:
            samples, reps = self._pair(samples, reps)
        if reps is None:
            return float(samples.mean()), float(samples.std(ddof=1) / sqrt(samples.size))
        counts = np.bincount(reps)
        means = np.bincount(reps, weights=samples) / counts
        return float(means.mean()), float(means.std(ddof=1) / sqrt(means.size))

    # ---------------------------------------------------------------- pricing
    def price(self, option) -> PricingResult:
        steps = self.steps_for(option)
        disc = exp(-self.model.r * option.T)

        if isinstance(option, AmericanOption):
            batches = list(self.path_batches(option, batch_size=self.n_paths))
            paths = np.concatenate([b[1] for b in batches])
            reps = None if batches[0][2] is None else np.concatenate([b[2] for b in batches])
            y = self._longstaff_schwartz(option, paths)
            x = disc * self._control(option, paths) if self.control_variate else None
        else:
            ys, xs, rs = [], [], []
            for _, paths, rep in self.path_batches(option):
                ys.append(disc * option.payoff(paths))
                rs.append(rep)
                if self.control_variate:
                    xs.append(disc * self._control(option, paths))
            y = np.concatenate(ys)
            x = np.concatenate(xs) if self.control_variate else None
            reps = None if rs[0] is None else np.concatenate(rs)

        # Pair first, so that beta is fitted to the samples the error is computed from.
        y, paired_reps = self._pair(y, reps)
        if self.control_variate:
            x, _ = self._pair(x, reps)
            y = self._apply_control(y, x, self._control_mean(option, steps))
        price, se = self.estimate(y, paired_reps, paired=True)
        return PricingResult(price=price, std_error=se, n_paths=self.n_paths)

    # -------------------------------------------------------- control variate
    @staticmethod
    def _is_arith_asian(option):
        return isinstance(option, AsianOption) and option.average == "arithmetic"

    def _control(self, option, paths):
        """Undiscounted control payoff."""
        if self._is_arith_asian(option):
            geo = np.exp(np.log(paths[:, 1:]).mean(axis=1))
            return _vanilla(geo, option.K, option.kind)
        if isinstance(option, AmericanOption):
            return _vanilla(paths[:, -1], option.K, option.kind)
        return paths[:, -1]

    def _control_mean(self, option, steps):
        """Expectation of the discounted control payoff."""
        m = self.model
        if self._is_arith_asian(option):
            return geometric_asian_price(m.S0, option.K, option.T, m.r, m.sigma, steps, m.q, option.kind)
        if isinstance(option, AmericanOption):
            return black_scholes_price(m.S0, option.K, option.T, m.r, m.sigma, m.q, option.kind)
        return m.S0 * exp(-m.q * option.T)

    @staticmethod
    def _apply_control(y, x, x_mean):
        cov = np.cov(y, x)
        beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
        return y - beta * (x - x_mean)

    # ------------------------------------------------------ Longstaff-Schwartz
    def _longstaff_schwartz(self, option, paths):
        """Discounted cash flow per path under the LSM exercise policy."""
        n_steps = paths.shape[1] - 1
        dt = option.T / n_steps
        step_disc = exp(-self.model.r * dt)
        cash = option.exercise_value(paths[:, -1])
        for t in range(n_steps - 1, 0, -1):
            cash *= step_disc
            spot = paths[:, t]
            exercise = option.exercise_value(spot)
            itm = exercise > 0
            if itm.sum() <= self.lsm_degree + 1:
                continue
            x = spot[itm] / option.K
            basis = np.vander(x, self.lsm_degree + 1)
            coef, *_ = np.linalg.lstsq(basis, cash[itm], rcond=None)
            continuation = basis @ coef
            ex_now = exercise[itm] > continuation
            idx = np.flatnonzero(itm)[ex_now]
            cash[idx] = exercise[idx]
        return cash * step_disc
