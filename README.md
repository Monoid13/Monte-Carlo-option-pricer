# Monte Carlo Option Pricer

Prices options under geometric Brownian motion by Monte Carlo, in NumPy, with
an optional multithreaded C++ engine for speed.

It handles European, Asian, barrier, lookback and American options
(Longstaff–Schwartz). Every price comes with a standard error, and the tests
check results against Black–Scholes and other closed forms.

What's in it:

- antithetic variates, control variates, and Sobol sequences with a Brownian bridge
- Greeks by bump-and-reprice, pathwise or likelihood-ratio methods
- a C++ engine using `std::thread` that's about 30x faster than NumPy on 4 cores
  and gives the same answer for any number of threads ([benchmarks](benchmarks/README.md))

## Install

```bash
pip install -e ".[test]"
```

The C++ engine is optional:

```bash
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
```

## Example

```python
from mcpricer import GBM, MonteCarloPricer, AsianOption, AmericanOption, mc_greeks

model = GBM(S0=100, r=0.05, sigma=0.2)
pricer = MonteCarloPricer(model, n_paths=200_000, n_steps=252, control_variate=True, seed=42)

print(pricer.price(AsianOption(K=100, T=1.0)))
print(pricer.price(AmericanOption(K=100, T=1.0, kind="put")))
print(mc_greeks(pricer, AsianOption(K=100, T=1.0), method="pathwise"))
```

Or from the command line:

```bash
python -m mcpricer asian --sampler sobol --greeks --greeks-method pathwise
```

Run `python -m mcpricer --help` for all the options.

## A few notes

- Pathwise Greeks are the most accurate but need a continuous payoff, so use
  `likelihood_ratio` for barriers. `method="auto"` picks for you.
- Bumped Greeks need a fixed `seed`, so each re-pricing uses the same random numbers.
- Sobol works best with a power of two paths per replicate. It needs SciPy.
- The American price is fitted and evaluated on the same paths, so it's
  slightly biased upwards.

## Tests

```bash
pytest
```

The C++ tests are skipped if the engine isn't built.
