import numpy as np
import pytest

from mcpricer import (
    GBM, AmericanOption, AsianOption, BarrierOption, EuropeanOption, LookbackOption,
    MonteCarloPricer, black_scholes_greeks, black_scholes_price, mc_greeks,
)
from mcpricer.__main__ import main
from mcpricer.analytic import geometric_asian_price

S0, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.2
MODEL = GBM(S0, R, SIGMA)


def within(result, target, n_se=4):
    return abs(result.price - target) < n_se * result.std_error


# ----------------------------------------------------------------- analytic
def test_put_call_parity():
    for q in (0.0, 0.03):
        c = black_scholes_price(S0, 110, T, R, SIGMA, q, "call")
        p = black_scholes_price(S0, 110, T, R, SIGMA, q, "put")
        assert c - p == pytest.approx(S0 * np.exp(-q * T) - 110 * np.exp(-R * T))


def test_black_scholes_reference_value():
    assert black_scholes_price(S0, K, T, R, SIGMA) == pytest.approx(10.450583572, abs=1e-8)


# ----------------------------------------------------------------- european
@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("antithetic", [False, True])
@pytest.mark.parametrize("cv", [False, True])
def test_european_matches_black_scholes(kind, antithetic, cv):
    pricer = MonteCarloPricer(MODEL, 100_000, antithetic=antithetic, control_variate=cv, seed=7)
    res = pricer.price(EuropeanOption(K, T, kind))
    assert within(res, black_scholes_price(S0, K, T, R, SIGMA, kind=kind))


def test_dividend_yield():
    model = GBM(S0, R, SIGMA, q=0.03)
    res = MonteCarloPricer(model, 100_000, seed=1).price(EuropeanOption(105, T))
    assert within(res, black_scholes_price(S0, 105, T, R, SIGMA, 0.03))


def test_variance_reduction_lowers_std_error():
    opt = EuropeanOption(K, T)
    plain = MonteCarloPricer(MODEL, 100_000, antithetic=False, seed=3).price(opt)
    both = MonteCarloPricer(MODEL, 100_000, antithetic=True, control_variate=True, seed=3).price(opt)
    assert both.std_error < 0.8 * plain.std_error


def test_reproducible_with_seed_and_batching_invariant():
    opt = AsianOption(K, T)
    a = MonteCarloPricer(MODEL, 20_000, 12, seed=11).price(opt)
    b = MonteCarloPricer(MODEL, 20_000, 12, seed=11).price(opt)
    assert a.price == b.price
    c = MonteCarloPricer(MODEL, 20_000, 12, seed=11, batch_size=3_000).price(opt)
    assert np.isfinite(c.price) and within(c, a.price, n_se=6)


# -------------------------------------------------------------------- asian
def test_geometric_asian_matches_closed_form():
    res = MonteCarloPricer(MODEL, 100_000, 12, seed=2).price(AsianOption(K, T, average="geometric"))
    assert within(res, geometric_asian_price(S0, K, T, R, SIGMA, 12))


def test_arithmetic_asian_control_variate():
    opt = AsianOption(K, T)
    plain = MonteCarloPricer(MODEL, 100_000, 12, seed=4).price(opt)
    cv = MonteCarloPricer(MODEL, 100_000, 12, seed=4, control_variate=True).price(opt)
    assert cv.std_error < plain.std_error / 10
    assert abs(cv.price - plain.price) < 4 * plain.std_error
    # Arithmetic mean >= geometric mean, so the call is worth at least the geometric one.
    assert cv.price > geometric_asian_price(S0, K, T, R, SIGMA, 12)


# ------------------------------------------------------------------ barrier
def test_in_out_parity():
    pricer = MonteCarloPricer(MODEL, 50_000, 50, seed=5)
    out = pricer.price(BarrierOption(K, T, barrier=120, barrier_type="up-and-out"))
    knock_in = pricer.price(BarrierOption(K, T, barrier=120, barrier_type="up-and-in"))
    vanilla = MonteCarloPricer(MODEL, 50_000, 50, seed=5).price(EuropeanOption(K, T))
    # Same seed but different step counts, so compare within noise.
    assert abs(out.price + knock_in.price - vanilla.price) < 4 * vanilla.std_error


def test_barrier_far_away_equals_vanilla():
    res = MonteCarloPricer(MODEL, 50_000, 20, seed=6).price(
        BarrierOption(K, T, barrier=1e6, barrier_type="up-and-out"))
    assert within(res, black_scholes_price(S0, K, T, R, SIGMA))


def test_barrier_rejects_bad_type():
    with pytest.raises(ValueError):
        MonteCarloPricer(MODEL, 100, 2, seed=0).price(BarrierOption(K, T, barrier=120, barrier_type="sideways"))


# ----------------------------------------------------------------- lookback
def test_lookback_dominates_european():
    pricer = MonteCarloPricer(MODEL, 50_000, 50, seed=8)
    euro = black_scholes_price(S0, K, T, R, SIGMA)
    assert pricer.price(LookbackOption(K, T)).price > euro
    assert pricer.price(LookbackOption(K, T, floating=True)).price > euro


# ----------------------------------------------------------------- american
def test_american_put_reference():
    # Longstaff & Schwartz (2001) table 1: S=36, K=40, r=6%, sigma=20%, T=1 -> 4.478
    model = GBM(36, 0.06, 0.2)
    res = MonteCarloPricer(model, 100_000, 50, seed=9).price(AmericanOption(40, 1.0, "put"))
    assert res.price == pytest.approx(4.478, abs=0.03)
    assert res.price > black_scholes_price(36, 40, 1.0, 0.06, 0.2, kind="put")


def test_american_call_no_dividend_equals_european():
    res = MonteCarloPricer(MODEL, 50_000, 50, seed=10).price(AmericanOption(K, T, "call"))
    assert within(res, black_scholes_price(S0, K, T, R, SIGMA), n_se=5)


# ------------------------------------------------------------------- greeks
@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_black_scholes(kind):
    pricer = MonteCarloPricer(MODEL, 200_000, 1, seed=12)
    mc = mc_greeks(pricer, EuropeanOption(K, T, kind))
    bs = black_scholes_greeks(S0, K, T, R, SIGMA, kind=kind)
    assert mc["delta"] == pytest.approx(bs["delta"], abs=0.01)
    assert mc["gamma"] == pytest.approx(bs["gamma"], rel=0.1)
    assert mc["vega"] == pytest.approx(bs["vega"], rel=0.02)
    assert mc["rho"] == pytest.approx(bs["rho"], rel=0.02)
    assert mc["theta"] == pytest.approx(bs["theta"], rel=0.05)


def test_greeks_require_seed():
    with pytest.raises(ValueError):
        mc_greeks(MonteCarloPricer(MODEL, 1000), EuropeanOption(K, T))


# --------------------------------------------------------------- validation
def test_input_validation():
    with pytest.raises(ValueError):
        GBM(-1, R, SIGMA)
    with pytest.raises(ValueError):
        EuropeanOption(K, T, "straddle")
    with pytest.raises(ValueError):
        EuropeanOption(K, 0)


def test_cli_runs(capsys):
    main(["european", "--paths", "20000", "--greeks"])
    out = capsys.readouterr().out
    assert "Monte Carlo" in out and "Black-Scholes" in out and "delta" in out


def test_american_european_control_variate():
    model, opt = GBM(36, 0.06, 0.2), AmericanOption(40, 1.0, "put")
    for antithetic in (False, True):
        plain = MonteCarloPricer(model, 50_000, 50, antithetic=antithetic, seed=9).price(opt)
        cv = MonteCarloPricer(model, 50_000, 50, antithetic=antithetic, seed=9, control_variate=True).price(opt)
        # Beta is fitted after antithetic pairing, so the control never hurts.
        assert cv.std_error < plain.std_error
        assert cv.price == pytest.approx(4.478, abs=0.03)


def test_option_validation_at_construction():
    with pytest.raises(ValueError):
        AsianOption(K, T, average="harmonic")
    with pytest.raises(ValueError):
        BarrierOption(K, T, barrier=-5)


# ---------------------------------------------------------------- sobol QMC
def test_brownian_bridge_covariance():
    from mcpricer.qmc import BrownianBridge

    for d in (1, 2, 5, 16):
        z = np.random.default_rng(0).standard_normal((100_000, d))
        w = np.cumsum(BrownianBridge(d).increments(z), axis=1)
        t = np.arange(1, d + 1)
        cov = np.atleast_2d(np.cov(w.T))
        assert np.allclose(cov, np.minimum.outer(t, t), atol=0.05 * d)


def test_sobol_european_and_geometric_asian():
    sobol = MonteCarloPricer(MODEL, 2**15, 1, seed=1, sampler="sobol")
    res = sobol.price(EuropeanOption(K, T))
    assert within(res, black_scholes_price(S0, K, T, R, SIGMA))
    exact = geometric_asian_price(S0, K, T, R, SIGMA, 32)
    asian = MonteCarloPricer(MODEL, 2**15, 32, seed=1, sampler="sobol").price(AsianOption(K, T, average="geometric"))
    assert within(asian, exact)
    pseudo = MonteCarloPricer(MODEL, 2**15, 32, seed=1).price(AsianOption(K, T, average="geometric"))
    assert asian.std_error < pseudo.std_error / 5


def test_sobol_reproducible_and_rounds_paths():
    a = MonteCarloPricer(MODEL, 1000, 8, seed=4, sampler="sobol", qmc_replicates=8)
    assert a.n_paths % 16 == 0 and a.n_paths >= 1000
    b = MonteCarloPricer(MODEL, 1000, 8, seed=4, sampler="sobol", qmc_replicates=8)
    assert a.price(AsianOption(K, T)).price == b.price(AsianOption(K, T)).price
    with pytest.raises(ValueError):
        MonteCarloPricer(MODEL, 1000, sampler="halton")


def test_sobol_american():
    res = MonteCarloPricer(GBM(36, 0.06, 0.2), 2**15, 50, seed=9, sampler="sobol").price(
        AmericanOption(40, 1.0, "put"))
    assert res.price == pytest.approx(4.478, abs=0.03)


# ----------------------------------------------- pathwise / likelihood ratio
@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("method", ["pathwise", "lr"])
def test_estimator_greeks_match_black_scholes(kind, method):
    model = GBM(S0, R, SIGMA, q=0.02)
    pricer = MonteCarloPricer(model, 200_000, 1, seed=12)
    g, e = mc_greeks(pricer, EuropeanOption(K, T, kind), method=method, return_errors=True)
    bs = black_scholes_greeks(S0, K, T, R, SIGMA, 0.02, kind)
    for name in ("delta", "gamma", "vega", "rho"):
        assert abs(g[name] - bs[name]) < 4 * e[name], name
    assert g["theta"] == pytest.approx(bs["theta"], rel=0.05)


def test_pathwise_beats_likelihood_ratio_on_smooth_payoff():
    pricer = MonteCarloPricer(MODEL, 50_000, 1, seed=1)
    _, pw = mc_greeks(pricer, EuropeanOption(K, T), method="pathwise", return_errors=True)
    _, lr = mc_greeks(pricer, EuropeanOption(K, T), method="lr", return_errors=True)
    assert pw["delta"] < lr["delta"] / 3 and pw["vega"] < lr["vega"] / 2


def test_pathwise_asian_matches_bump():
    pricer = MonteCarloPricer(MODEL, 50_000, 16, seed=2)
    opt = AsianOption(K, T)
    pw, err = mc_greeks(pricer, opt, method="pathwise", return_errors=True)
    bump = mc_greeks(pricer, opt, method="bump")
    assert abs(pw["delta"] - bump["delta"]) < 4 * err["delta"]
    assert abs(pw["vega"] - bump["vega"]) < 4 * err["vega"]
    assert abs(pw["rho"] - bump["rho"]) < 4 * err["rho"]


def test_pathwise_floating_lookback_is_homogeneous():
    # A floating-strike lookback is homogeneous of degree one in S0, so delta = price / S0.
    pricer = MonteCarloPricer(MODEL, 20_000, 20, seed=3)
    g = mc_greeks(pricer, LookbackOption(K, T, floating=True), method="pathwise")
    assert g["delta"] == pytest.approx(g["price"] / S0, rel=1e-10)


def test_likelihood_ratio_barrier():
    far = BarrierOption(K, T, barrier=1e6)
    g, e = mc_greeks(MonteCarloPricer(MODEL, 200_000, 4, seed=5), far, method="lr", return_errors=True)
    bs = black_scholes_greeks(S0, K, T, R, SIGMA)
    for name in ("delta", "vega", "rho"):
        assert abs(g[name] - bs[name]) < 4 * e[name], name
    # Close to an up-and-out barrier the delta turns negative.
    near = mc_greeks(MonteCarloPricer(MODEL, 100_000, 12, seed=5), BarrierOption(K, T, barrier=115), method="lr")
    assert near["delta"] < 0


def test_greeks_method_selection():
    from mcpricer.greeks import resolve_method

    assert resolve_method(EuropeanOption(K, T), "auto") == "pathwise"
    assert resolve_method(BarrierOption(K, T, barrier=120), "auto") == "likelihood_ratio"
    assert resolve_method(AmericanOption(K, T), "auto") == "bump"
    with pytest.raises(ValueError):
        resolve_method(BarrierOption(K, T, barrier=120), "pathwise")
    with pytest.raises(ValueError):
        resolve_method(AmericanOption(K, T), "lr")
    # Estimator Greeks do not need a seed.
    g = mc_greeks(MonteCarloPricer(MODEL, 10_000, 1), EuropeanOption(K, T), method="pathwise")
    assert g["delta"] == pytest.approx(0.6368, abs=0.02)


# ------------------------------------------------------------ native engine
native = pytest.importorskip("mcpricer.native")
needs_native = pytest.mark.skipif(not native.native_available(), reason="C++ engine not built")


@needs_native
@pytest.mark.parametrize("kind", ["call", "put"])
def test_native_european(kind):
    res = native.price_native(MODEL, EuropeanOption(K, T, kind), 1_000_000, seed=1)
    assert within(res, black_scholes_price(S0, K, T, R, SIGMA, kind=kind))


@needs_native
def test_native_thread_count_invariant():
    opt = AsianOption(K, T)
    prices = {native.price_native(MODEL, opt, 100_000, 50, seed=3, threads=t).price for t in (1, 2, 3, 4)}
    assert len(prices) == 1


@needs_native
@pytest.mark.parametrize("option", [
    AsianOption(K, T), AsianOption(K, T, "put", average="geometric"),
    BarrierOption(K, T, barrier=120), BarrierOption(K, T, "put", barrier=90, barrier_type="down-and-in"),
    LookbackOption(K, T), LookbackOption(K, T, "put", floating=True),
])
def test_native_matches_numpy(option):
    a = native.price_native(MODEL, option, 200_000, 32, seed=1)
    b = MonteCarloPricer(MODEL, 200_000, 32, seed=2).price(option)
    assert abs(a.price - b.price) < 4 * np.hypot(a.std_error, b.std_error)


@needs_native
def test_native_geometric_asian_closed_form():
    res = native.price_native(MODEL, AsianOption(K, T, average="geometric"), 500_000, 12, seed=8)
    assert within(res, geometric_asian_price(S0, K, T, R, SIGMA, 12))


@needs_native
def test_native_rejects_american():
    with pytest.raises(ValueError):
        native.price_native(MODEL, AmericanOption(K, T), 1000)


def test_cli_sobol_and_greek_methods(capsys):
    main(["asian", "--paths", "4096", "--steps", "16", "--sampler", "sobol",
          "--greeks", "--greeks-method", "pathwise"])
    out = capsys.readouterr().out
    assert "Monte Carlo" in out and "pathwise" in out and "vega" in out


def test_estimator_theta_with_control_variate():
    pricer = MonteCarloPricer(MODEL, 50_000, 1, control_variate=True, seed=4)
    bs = black_scholes_greeks(S0, K, T, R, SIGMA)
    for method in ("pathwise", "lr"):
        assert mc_greeks(pricer, EuropeanOption(K, T), method=method)["theta"] == pytest.approx(bs["theta"], rel=0.05)
