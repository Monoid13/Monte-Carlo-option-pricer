"""Monte Carlo Greeks: bump-and-reprice, pathwise and likelihood-ratio estimators.

Under GBM, S_t = S0 exp((r - q - sigma^2/2) t + sigma W_t), so each path point
moves with the parameters along a known direction:

    dS_t/dS0    = S_t / S0
    dS_t/dsigma = S_t (log(S_t/S0) - (r - q + sigma^2/2) t) / sigma
    dS_t/dr     = S_t t

Pathwise Greeks differentiate the payoff along these directions. They need a
payoff that is Lipschitz in the path (European, Asian, lookback); barriers and
digitals jump, so the derivative misses the jump.

Likelihood-ratio Greeks differentiate the density of the normals instead and
multiply the payoff by a score, so any payoff works. The price is a variance
that grows with the number of time steps the parameter enters through.

Gamma by the pathwise method uses the mixed estimator: the likelihood-ratio
derivative of the pathwise delta, since the delta itself has a kink.
"""

from dataclasses import replace
from math import exp, sqrt

import numpy as np

from .pricer import MonteCarloPricer

ONE_DAY = 1.0 / 365.0
METHODS = ("bump", "pathwise", "likelihood_ratio", "auto")
_ALIASES = {"lr": "likelihood_ratio", "pw": "pathwise", "fd": "bump"}
_NAMES = ("price", "delta", "gamma", "vega", "rho")


def resolve_method(option, method):
    method = _ALIASES.get(method, method)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if method == "auto":
        if option.early_exercise:
            return "bump"
        return "pathwise" if option.has_pathwise_derivative else "likelihood_ratio"
    if method != "bump" and option.early_exercise:
        raise ValueError("pathwise and likelihood-ratio Greeks need a fixed exercise policy; use method='bump'")
    if method == "pathwise" and not option.has_pathwise_derivative:
        raise ValueError(f"{type(option).__name__} has no pathwise derivative; use 'likelihood_ratio'")
    return method


def mc_greeks(
    pricer: MonteCarloPricer,
    option,
    method="bump",
    rel_spot_bump=0.01,
    vol_bump=0.01,
    rate_bump=0.0001,
    return_errors=False,
):
    """Monte Carlo Greeks: delta, gamma, vega, theta and rho.

    method : 'bump' (central finite differences with common random numbers),
        'pathwise', 'likelihood_ratio' (alias 'lr'), or 'auto', which takes
        pathwise where the payoff allows it, likelihood-ratio otherwise, and
        bump for early-exercise contracts.

    Theta is per year, vega per unit of volatility and rho per unit of rate,
    matching black_scholes_greeks. Theta is always a one-day bump with common
    random numbers. The bump method needs a pricer with a fixed seed.

    With return_errors=True, returns (greeks, std_errors). Standard errors are
    given for the pathwise and likelihood-ratio estimates and for the price.
    """
    method = resolve_method(option, method)
    if method == "bump":
        if pricer.seed is None:
            raise ValueError("bumped Greeks need a pricer with a fixed seed (common random numbers)")
        greeks, errors = _bump_greeks(pricer, option, rel_spot_bump, vol_bump, rate_bump)
    else:
        greeks, errors = _estimator_greeks(pricer, option, method)
        # Difference two prices from the same estimator (and control variate), not
        # the estimator's price against a control-variate price.
        seeded = pricer if pricer.seed is not None else pricer.with_seed(_fresh_seed())
        theta = _theta(seeded, option, seeded.price(option).price)
        if theta is not None:
            greeks["theta"] = theta
    return (greeks, errors) if return_errors else greeks


def _fresh_seed():
    return int(np.random.SeedSequence().generate_state(1)[0])


def _theta(pricer, option, base):
    if option.T <= ONE_DAY:
        return None
    return (pricer.price(replace(option, T=option.T - ONE_DAY)).price - base) / ONE_DAY


def _bump_greeks(pricer, option, rel_spot_bump, vol_bump, rate_bump):
    m = pricer.model

    def px(model=m, opt=option):
        return pricer.with_model(model).price(opt)

    base_result = px()
    base = base_result.price
    h = rel_spot_bump * m.S0
    up, down = px(m.bump(S0=m.S0 + h)).price, px(m.bump(S0=m.S0 - h)).price
    greeks = {
        "price": base,
        "delta": (up - down) / (2 * h),
        "gamma": (up - 2 * base + down) / h**2,
        "vega": (px(m.bump(sigma=m.sigma + vol_bump)).price - px(m.bump(sigma=m.sigma - vol_bump)).price) / (2 * vol_bump),
        "rho": (px(m.bump(r=m.r + rate_bump)).price - px(m.bump(r=m.r - rate_bump)).price) / (2 * rate_bump),
    }
    theta = _theta(pricer, option, base)
    if theta is not None:
        greeks["theta"] = theta
    return greeks, {"price": base_result.std_error}


def _estimator_greeks(pricer, option, method):
    m = pricer.model
    if m.sigma <= 0:
        raise ValueError("pathwise and likelihood-ratio Greeks need sigma > 0")
    S0, r, q, sigma, T = m.S0, m.r, m.q, m.sigma, option.T
    steps = pricer.steps_for(option)
    dt = T / steps
    sd = sigma * sqrt(dt)  # standard deviation of one log-increment
    t = np.arange(steps + 1) * dt
    disc = exp(-r * T)

    samples = {name: [] for name in _NAMES}
    reps = []
    for z, paths, rep in pricer.path_batches(option):
        f = disc * option.payoff(paths)
        z1 = z[:, 0]
        if method == "pathwise":
            def d(dpaths):
                return disc * option.payoff_derivative(paths, dpaths)

            delta = d(paths / S0)
            gamma = delta * (z1 / (S0 * sd) - 1.0 / S0)
            vega = d(paths * (np.log(paths / S0) - (r - q + 0.5 * sigma**2) * t) / sigma)
            rho = d(paths * t) - T * f
        else:
            delta = f * z1 / (S0 * sd)
            gamma = f * (z1**2 - 1.0 - sd * z1) / (S0 * sd) ** 2
            vega = f * ((z**2 - 1.0) / sigma - sqrt(dt) * z).sum(axis=1)
            rho = f * (sqrt(dt) / sigma * z.sum(axis=1) - T)
        for name, value in zip(_NAMES, (f, delta, gamma, vega, rho)):
            samples[name].append(value)
        reps.append(rep)

    reps = None if reps[0] is None else np.concatenate(reps)
    greeks, errors = {}, {}
    for name in _NAMES:
        greeks[name], errors[name] = pricer.estimate(np.concatenate(samples[name]), reps)
    return greeks, errors
