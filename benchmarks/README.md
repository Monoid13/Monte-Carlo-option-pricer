# Benchmarks

Measured on a 4-core Intel Xeon @ 2.10 GHz (cloud VM), GCC 13, NumPy 2.5,
C++ engine built with the default `-O3 -march=native -ffast-math`. Times are
wall-clock and the best of a few runs; expect a few percent of noise.

Reproduce with:

```bash
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
./build/mcpricer_bench 400000 252      # C++ thread scaling
python benchmarks/benchmark.py         # NumPy vs C++, variance reduction, Greeks
```

## C++ engine: thread scaling (`mcpricer_bench 400000 252`)

Each thread count produces the same price to the last bit, because paths are
split into fixed chunks with their own random streams (see `cpp/include/mcpricer/engine.hpp`).

```
European call: 8000000 paths x 1 steps
 threads   time [s]     path-steps/s   speedup  efficiency        price       s.e.
       1      0.056        1.417e+08     1.00x        100%    10.456228   0.003679
       2      0.030        2.662e+08     1.88x         94%    10.456228   0.003679
       4      0.015        5.349e+08     3.77x         94%    10.456228   0.003679
prices identical across thread counts: yes

Arithmetic Asian call: 400000 paths x 252 steps
 threads   time [s]     path-steps/s   speedup  efficiency        price       s.e.
       1      0.291        3.462e+08     1.00x        100%     5.777116   0.008741
       2      0.143        7.026e+08     2.03x        101%     5.777116   0.008741
       4      0.073        1.377e+09     3.98x         99%     5.777116   0.008741
prices identical across thread counts: yes

Up-and-out call (H=120): 400000 paths x 252 steps
 threads   time [s]     path-steps/s   speedup  efficiency        price       s.e.
       1      0.205        4.928e+08     1.00x        100%     1.322758   0.005038
       2      0.101        1.003e+09     2.03x        102%     1.322758   0.005038
       4      0.053        1.898e+09     3.85x         96%     1.322758   0.005038
prices identical across thread counts: yes
```

## SIMD

The inner loops run across a block of paths, so with `-ffast-math` GCC calls
glibc's vectorised `exp`/`log`/`sin`/`cos`. Building without it
(`-DMCPRICER_FAST_MATH=OFF`) gives scalar code with the same prices:

| 400,000 paths x 252 steps, 1 thread | scalar | vectorised | gain |
|---|---:|---:|---:|
| Arithmetic Asian call | 1.361 s | 0.291 s | 4.7x |
| Up-and-out call | 0.894 s | 0.205 s | 4.4x |

Together, SIMD and 4 threads take the Asian from 1.36 s to 0.073 s, about 18x.

## Throughput (400,000 paths x 252 steps, arithmetic Asian call)

| engine | threads | time [s] | paths/s | speedup vs NumPy | price | s.e. |
|---|---:|---:|---:|---:|---:|---:|
| NumPy | 1 | 2.455 | 162,929 | 1.0x | 5.788368 | 0.008803 |
| C++ | 1 | 0.300 | 1,332,354 | 8.2x | 5.782086 | 0.008780 |
| C++ | 2 | 0.158 | 2,533,364 | 15.5x | 5.782086 | 0.008780 |
| C++ | 4 | 0.077 | 5,183,926 | 31.8x | 5.782086 | 0.008780 |

## Variance reduction (65,536 paths x 64 steps, arithmetic Asian call)

Efficiency = 1 / (variance x time), relative to plain Monte Carlo.

| method | price | s.e. | time [s] | s.e. reduction | efficiency gain |
|---|---:|---:|---:|---:|---:|
| plain | 5.815852 | 3.15e-02 | 0.11 | 1.0x | 1x |
| antithetic | 5.861160 | 2.20e-02 | 0.08 | 1.4x | 3x |
| control variate | 5.837135 | 8.76e-04 | 0.11 | 36.0x | 1,289x |
| antithetic + control variate | 5.836203 | 9.22e-04 | 0.09 | 34.2x | 1,499x |
| Sobol + Brownian bridge | 5.836183 | 1.16e-03 | 0.19 | 27.2x | 445x |
| Sobol + control variate | 5.836715 | 2.00e-04 | 0.19 | 157.4x | 14,874x |

## Greek estimators (200,000 paths; standard errors)

| option | method | delta | s.e. | gamma | s.e. | vega | s.e. |
|---|---|---:|---:|---:|---:|---:|---:|
| European call | pathwise | 0.6366 | 4.5e-04 | 0.01875 | 7.4e-05 | 37.496 | 1.5e-01 |
| European call | likelihood_ratio | 0.6355 | 2.9e-03 | 0.01855 | 3.0e-04 | 37.095 | 6.0e-01 |
| Arithmetic Asian call | pathwise | 0.5896 | 4.5e-04 | 0.03269 | 6.4e-04 | 21.977 | 7.5e-02 |
| Arithmetic Asian call | likelihood_ratio | 0.5990 | 9.0e-03 | 0.02884 | 5.4e-03 | 21.355 | 1.3e+00 |
| Up-and-out call (H=120) | likelihood_ratio | -0.0188 | 3.4e-03 | -0.00582 | 1.9e-03 | -15.149 | 4.9e-01 |
