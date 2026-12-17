"""Benchmarks: python benchmarks/benchmark.py [--quick]

1. Throughput of the NumPy engine against the C++ engine on 1..N threads.
2. Variance reduction: standard error and work-normalised efficiency of each
   technique on an arithmetic Asian call.
3. Greeks: standard errors of pathwise and likelihood-ratio estimators.

Prints Markdown tables. Needs SciPy (Sobol) and a built native engine for
part 1 (skipped otherwise).
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcpricer import GBM, AsianOption, BarrierOption, EuropeanOption, MonteCarloPricer, mc_greeks  # noqa: E402
from mcpricer.native import hardware_threads, native_available, price_native  # noqa: E402

MODEL = GBM(S0=100.0, r=0.05, sigma=0.2)


def timed(fn, repeat=3):
    best, out = float("inf"), None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


def throughput(paths, steps):
    print(f"\n### Throughput ({paths:,} paths x {steps} steps, arithmetic Asian call)\n")
    option = AsianOption(K=100.0, T=1.0)
    print("| engine | threads | time [s] | paths/s | speedup vs NumPy | price | s.e. |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    res, t_np = timed(lambda: MonteCarloPricer(MODEL, paths, steps, seed=1).price(option), repeat=2)
    print(f"| NumPy | 1 | {t_np:.3f} | {paths / t_np:,.0f} | 1.0x | {res.price:.6f} | {res.std_error:.6f} |")
    if not native_available():
        print("\n(native engine not built: skipped)")
        return
    hw = hardware_threads()
    counts = sorted({1, 2, 4, 8, 16, 32, hw} & set(range(1, hw + 1)))
    for t in counts:
        res, sec = timed(lambda: price_native(MODEL, option, paths, steps, seed=1, threads=t))
        print(f"| C++ | {t} | {sec:.3f} | {paths / sec:,.0f} | {t_np / sec:.1f}x | {res.price:.6f} | {res.std_error:.6f} |")


def variance_reduction(paths, steps):
    print(f"\n### Variance reduction ({paths:,} paths x {steps} steps, arithmetic Asian call)\n")
    print("Efficiency = 1 / (variance x time), relative to plain Monte Carlo.\n")
    option = AsianOption(K=100.0, T=1.0)
    configs = [
        ("plain", dict(antithetic=False)),
        ("antithetic", dict(antithetic=True)),
        ("control variate", dict(antithetic=False, control_variate=True)),
        ("antithetic + control variate", dict(antithetic=True, control_variate=True)),
        ("Sobol + Brownian bridge", dict(antithetic=False, sampler="sobol")),
        ("Sobol + control variate", dict(antithetic=False, sampler="sobol", control_variate=True)),
    ]
    MonteCarloPricer(MODEL, 64, 4, sampler="sobol").price(option)  # warm-up: import SciPy
    print("| method | price | s.e. | time [s] | s.e. reduction | efficiency gain |")
    print("|---|---:|---:|---:|---:|---:|")
    base = None
    for name, kw in configs:
        res, sec = timed(lambda: MonteCarloPricer(MODEL, paths, steps, seed=7, **kw).price(option), repeat=1)
        work = res.std_error**2 * sec
        if base is None:
            base = (res.std_error, work)
        print(f"| {name} | {res.price:.6f} | {res.std_error:.2e} | {sec:.2f} | "
              f"{base[0] / res.std_error:.1f}x | {base[1] / work:,.0f}x |")


def greeks(paths, steps):
    print(f"\n### Greek estimators ({paths:,} paths; standard errors)\n")
    cases = [
        ("European call", EuropeanOption(100.0, 1.0), 1),
        ("Arithmetic Asian call", AsianOption(100.0, 1.0), steps),
        ("Up-and-out call (H=120)", BarrierOption(100.0, 1.0, barrier=120.0), steps),
    ]
    print("| option | method | delta | s.e. | gamma | s.e. | vega | s.e. |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for name, option, n_steps in cases:
        pricer = MonteCarloPricer(MODEL, paths, n_steps, seed=3)
        methods = ["pathwise", "likelihood_ratio"] if option.has_pathwise_derivative else ["likelihood_ratio"]
        for method in methods:
            g, e = mc_greeks(pricer, option, method=method, return_errors=True)
            print(f"| {name} | {method} | {g['delta']:.4f} | {e['delta']:.1e} | {g['gamma']:.5f} | "
                  f"{e['gamma']:.1e} | {g['vega']:.3f} | {e['vega']:.1e} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller problem sizes")
    a = ap.parse_args()
    scale = 4 if a.quick else 1
    throughput(400_000 // scale, 252)
    variance_reduction(2**16 // scale, 64)
    greeks(200_000 // scale, 64)


if __name__ == "__main__":
    main()
