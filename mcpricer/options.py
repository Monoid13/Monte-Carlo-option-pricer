"""Option contracts. Each maps simulated paths to undiscounted payoffs.

Contracts whose payoff is Lipschitz in the path also implement
``payoff_derivative(paths, dpaths)``: the directional derivative of the payoff
when every path point S_t moves by dpaths[:, t]. The pathwise Greeks use it.
"""

from dataclasses import dataclass

import numpy as np

KINDS = ("call", "put")
AVERAGES = ("arithmetic", "geometric")
BARRIER_TYPES = ("up-and-out", "down-and-out", "up-and-in", "down-and-in")


def _vanilla(x: np.ndarray, K: float, kind: str) -> np.ndarray:
    return np.maximum(x - K, 0.0) if kind == "call" else np.maximum(K - x, 0.0)


def _vanilla_derivative(x: np.ndarray, dx: np.ndarray, K: float, kind: str) -> np.ndarray:
    """Derivative of the vanilla payoff at x along dx (zero on the kink)."""
    return np.where(x > K, dx, 0.0) if kind == "call" else np.where(x < K, -dx, 0.0)


def _pick(a: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.take_along_axis(a, idx[:, None], axis=1)[:, 0]


@dataclass(frozen=True)
class _Option:
    K: float
    T: float
    kind: str = "call"

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.T <= 0:
            raise ValueError("T must be positive")

    # Path-independent contracts are simulated with a single exact GBM step.
    path_dependent = False
    early_exercise = False

    def payoff(self, paths: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    @property
    def has_pathwise_derivative(self) -> bool:
        return type(self).payoff_derivative is not _Option.payoff_derivative

    def payoff_derivative(self, paths: np.ndarray, dpaths: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            f"{type(self).__name__} has a discontinuous payoff; use likelihood-ratio Greeks"
        )


@dataclass(frozen=True)
class EuropeanOption(_Option):
    def payoff(self, paths):
        return _vanilla(paths[:, -1], self.K, self.kind)

    def payoff_derivative(self, paths, dpaths):
        return _vanilla_derivative(paths[:, -1], dpaths[:, -1], self.K, self.kind)


@dataclass(frozen=True)
class AsianOption(_Option):
    """Arithmetic- or geometric-average-price option over the monitoring dates."""

    average: str = "arithmetic"
    path_dependent = True

    def __post_init__(self):
        super().__post_init__()
        if self.average not in AVERAGES:
            raise ValueError(f"average must be one of {AVERAGES}, got {self.average!r}")

    def _average(self, monitored):
        if self.average == "arithmetic":
            return monitored.mean(axis=1)
        return np.exp(np.log(monitored).mean(axis=1))

    def payoff(self, paths):
        return _vanilla(self._average(paths[:, 1:]), self.K, self.kind)

    def payoff_derivative(self, paths, dpaths):
        monitored, dmon = paths[:, 1:], dpaths[:, 1:]
        avg = self._average(monitored)
        if self.average == "arithmetic":
            davg = dmon.mean(axis=1)
        else:
            davg = avg * (dmon / monitored).mean(axis=1)
        return _vanilla_derivative(avg, davg, self.K, self.kind)


@dataclass(frozen=True)
class BarrierOption(_Option):
    """Discretely monitored knock-in / knock-out barrier option.

    barrier_type is one of 'up-and-out', 'down-and-out', 'up-and-in', 'down-and-in'.
    The rebate is paid at expiry to an option that is knocked out, or never knocked in.
    """

    barrier: float = 0.0
    barrier_type: str = "up-and-out"
    rebate: float = 0.0
    path_dependent = True

    def __post_init__(self):
        super().__post_init__()
        if self.barrier_type not in BARRIER_TYPES:
            raise ValueError(f"barrier_type must be one of {BARRIER_TYPES}, got {self.barrier_type!r}")
        if self.barrier <= 0:
            raise ValueError("barrier must be positive")

    def payoff(self, paths):
        direction, _, knock = self.barrier_type.partition("-and-")
        if direction == "up":
            hit = (paths >= self.barrier).any(axis=1)
        else:
            hit = (paths <= self.barrier).any(axis=1)
        active = ~hit if knock == "out" else hit
        vanilla = _vanilla(paths[:, -1], self.K, self.kind)
        return np.where(active, vanilla, self.rebate)


@dataclass(frozen=True)
class LookbackOption(_Option):
    """Lookback option. floating=True gives the floating-strike variant (K ignored)."""

    floating: bool = False
    path_dependent = True

    def payoff(self, paths):
        hi, lo, last = paths.max(axis=1), paths.min(axis=1), paths[:, -1]
        if self.floating:
            return last - lo if self.kind == "call" else hi - last
        return _vanilla(hi if self.kind == "call" else lo, self.K, self.kind)

    def payoff_derivative(self, paths, dpaths):
        i_hi, i_lo = paths.argmax(axis=1), paths.argmin(axis=1)
        d_hi, d_lo, d_last = _pick(dpaths, i_hi), _pick(dpaths, i_lo), dpaths[:, -1]
        if self.floating:
            return d_last - d_lo if self.kind == "call" else d_hi - d_last
        if self.kind == "call":
            return _vanilla_derivative(_pick(paths, i_hi), d_hi, self.K, "call")
        return _vanilla_derivative(_pick(paths, i_lo), d_lo, self.K, "put")


@dataclass(frozen=True)
class AmericanOption(_Option):
    """American vanilla option, priced by Longstaff-Schwartz regression."""

    path_dependent = True
    early_exercise = True

    def exercise_value(self, spots: np.ndarray) -> np.ndarray:
        return _vanilla(spots, self.K, self.kind)

    def payoff(self, paths):
        # Used only for the exercise-at-expiry lower bound.
        return _vanilla(paths[:, -1], self.K, self.kind)
