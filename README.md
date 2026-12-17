# Monte Carlo Option Pricer

A vectorised Monte Carlo engine (NumPy) for pricing equity options under
geometric Brownian motion. It has variance reduction, quasi-Monte Carlo,
three ways to compute Greeks, closed-form benchmarks to check results
against, and an optional multithreaded C++ engine.

## Features

| Contract | Notes |
|---|---|
| European call/put | Checked against Black–Scholes–Merton |
| Asian (arithmetic / geometric) | Discretely monitored; geometric has an exact closed form |
| Barrier (up/down, in/out) | Discretely monitored, optional rebate |
| Lookback (fixed / floating strike) | |
| American call/put | Longstaff–Schwartz least-squares regression |

- **Exact GBM simulation** (log-Euler, no discretisation bias), with an optional dividend yield `q`.
- **Variance reduction**:
  - antithetic variates;
  - control variates: the closed-form geometric Asian for arithmetic Asians,
    the Black–Scholes European for Americans, and the discounted terminal
    spot otherwise;
  - **quasi-random Sobol sequences** (`sampler="sobol"`): scrambled Sobol
    points with Brownian-bridge path construction. Error bars come from
    independent scramblings (randomized QMC).
- **Greeks** (delta, gamma, vega, theta, rho) by three methods:
  - `bump`: central finite differences with common random numbers;
  - `pathwise`: differentiates the payoff along each path. Lowest variance;
    needs a continuous payoff (European, Asian, lookback);
  - `likelihood_ratio`: weights the payoff by the score of the path density.
    Works for discontinuous payoffs such as barriers;
  - `auto` picks pathwise where possible, then likelihood-ratio, and bump for Americans.
- **Multithreaded C++ engine** (`cpp/`, `std::thread`), with loops the compiler
  vectorises (SIMD). Its results do not depend on the thread count. It is
  callable from Python and has [benchmarks](benchmarks/README.md): about 33x
  faster than NumPy on 4 cores.
- **Error reporting**: every price comes with its standard error and a 95% confidence interval.
- **Batched simulation**, so memory use stays bounded when you run many paths.

## Install

```bash
pip install -e ".[test]"      # includes SciPy, needed only for sampler="sobol"
```

Optional C++ engine (needs CMake and a C++17 compiler):

```bash
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
```

`mcpricer.native` finds `build/libmcpricer_native.so` automatically; elsewhere,
point `MCPRICER_NATIVE_LIB` at the library.

## Usage

### Python

```python
from mcpricer import GBM, MonteCarloPricer, EuropeanOption, AsianOption, AmericanOption, mc_greeks

model = GBM(S0=100, r=0.05, sigma=0.2, q=0.0)
pricer = MonteCarloPricer(model, n_paths=200_000, n_steps=252,
                          antithetic=True, control_variate=True, seed=42)

print(pricer.price(EuropeanOption(K=100, T=1.0, kind="call")))
print(pricer.price(AsianOption(K=100, T=1.0, average="arithmetic")))
print(pricer.price(AmericanOption(K=100, T=1.0, kind="put")))

print(mc_greeks(pricer, EuropeanOption(K=100, T=1.0)))

# Quasi-Monte Carlo: 16 scrambled Sobol streams of 2^14 points each
qmc = MonteCarloPricer(model, n_paths=2**18, n_steps=64, sampler="sobol", seed=1)
print(qmc.price(AsianOption(K=100, T=1.0)))

# Pathwise / likelihood-ratio Greeks, with standard errors
greeks, errors = mc_greeks(pricer, AsianOption(K=100, T=1.0), method="pathwise", return_errors=True)

# Multithreaded C++ engine (European, Asian, barrier, lookback)
from mcpricer import price_native
print(price_native(model, AsianOption(K=100, T=1.0), n_paths=1_000_000, n_steps=252, threads=4))
```

### Command line

```bash
python -m mcpricer european --greeks --control-variate
```

```bash
python -m mcpricer american --kind put --S0 36 --K 40 --r 0.06 --steps 50
```

```bash
python -m mcpricer barrier --barrier 130 --barrier-type up-and-out --steps 252
```

```bash
python -m mcpricer asian --sampler sobol --greeks --greeks-method pathwise --native
```

Run `python -m mcpricer --help` for every option.

Example output:

```
Monte Carlo: price = 10.440935  (s.e. 0.008798, 95% CI [10.423691, 10.458178], 100,000 paths)
Black-Scholes: price = 10.450584

Greeks by bump
Greek       Monte Carlo       s.e.   Black-Scholes
delta          0.637638                   0.636831
gamma          0.018326                   0.018762
vega          37.440925                  37.524035
theta         -6.413843                  -6.414028
rho           53.332205                  53.232482
```

## Method notes

- **Antithetic pairs** are averaged before the standard error is computed, so the
  reported error treats each pair as one independent sample.
- **Control variate**: `Y* = Y − β(X − E[X])`. β is estimated from the sample
  covariance, after antithetic pairing, so it is fitted to the samples the
  error is computed from.
- **Sobol QMC**: the first Sobol coordinates are the most uniform. The Brownian
  bridge uses them for W(T) and then for successive midpoints, which carry most
  of the variance of the path. Each of `qmc_replicates` streams is scrambled
  independently. The price is the mean of the replicate means, and the
  standard error is their spread. Use a power of two paths per replicate for
  the best balance. On an arithmetic Asian, Sobol cuts the error ~27x at equal
  path count, and ~157x together with the control variate.
- **Pathwise Greeks** use `dS_t/dS0 = S_t/S0`, `dS_t/dσ = S_t(log(S_t/S0) − (r − q + σ²/2)t)/σ`
  and `dS_t/dr = t·S_t`, with each option's `payoff_derivative`. Gamma uses
  the mixed estimator: the likelihood-ratio derivative of the pathwise delta.
- **Likelihood-ratio Greeks** multiply the discounted payoff by the score of
  the normal increments, e.g. `Z₁/(S0·σ√Δt)` for delta. They are unbiased for
  any payoff, but their variance grows as the time step shrinks. Prefer
  pathwise when the payoff allows it.
- **Theta** is always a one-day bump with common random numbers, quoted per
  year. Vega is per unit of volatility. Bumped Greeks need a fixed `seed`.
  Gamma is the noisiest of them; bumped Greeks of discontinuous payoffs
  (barriers) are unreliable, so use `likelihood_ratio`.
- **Longstaff–Schwartz**: working backwards through the time steps, the discounted
  future cash flows of in-the-money paths are regressed on a cubic polynomial in
  `S/K`. A path exercises early when its immediate payoff beats the fitted
  continuation value. The estimate is in-sample, so it carries a small upward bias.
- **C++ engine**: paths are cut into chunks of 16,384. Each chunk has its own
  xoshiro256** stream, seeded from `(seed, chunk)`, and threads take chunks
  from an atomic counter. Chunk statistics are merged in a fixed order, so the
  price is the same for any thread count. Within a chunk, blocks of 512 paths
  are stored as arrays and stepped together, so `exp` and the Box–Muller
  transform vectorise.

## Tests

```bash
pytest
```

The tests check the pricer against Black–Scholes prices and Greeks (bump,
pathwise and likelihood-ratio), the geometric Asian closed form, put–call
parity, barrier in/out parity, the Brownian-bridge covariance, and the
Longstaff–Schwartz (2001) benchmark American put (S=36, K=40 → 4.478). They
also check the C++ engine against NumPy, and that its prices do not depend on
the thread count. The C++ tests are skipped if it is not built.
