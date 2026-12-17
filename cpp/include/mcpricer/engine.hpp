// Multithreaded Monte Carlo engine for GBM options (C++17, header-only).
//
// Paths are split into fixed-size chunks. Each chunk has its own random
// stream, seeded from (seed, chunk index), and worker threads take chunks
// from a shared atomic counter. Chunk results are merged in chunk order, so
// the price is bit-for-bit the same whatever the number of threads.
//
// Within a chunk, paths are processed in blocks laid out as plain arrays, and
// the inner loops run over paths. The compiler can then vectorise
// exp/log/sin/cos across paths (e.g. with -O3 -ffast-math on glibc).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

namespace mcp {

enum class Kind : int { Call = 0, Put = 1 };
enum class Style : int {
    European = 0,
    AsianArithmetic = 1,
    AsianGeometric = 2,
    Barrier = 3,
    LookbackFixed = 4,
    LookbackFloating = 5,
};
enum class BarrierType : int { UpAndOut = 0, DownAndOut = 1, UpAndIn = 2, DownAndIn = 3 };

struct Model {
    double S0, r, sigma, q;
};

struct Contract {
    Style style = Style::European;
    Kind kind = Kind::Call;
    double K = 100.0;
    double T = 1.0;
    double barrier = 0.0;
    BarrierType barrier_type = BarrierType::UpAndOut;
    double rebate = 0.0;
};

struct Config {
    std::uint64_t n_paths = 1'000'000;
    int n_steps = 252;           // ignored (1 step) for European options
    bool antithetic = true;
    std::uint64_t seed = 42;
    unsigned threads = 0;        // 0 = std::thread::hardware_concurrency()
};

struct Result {
    double price = 0.0;
    double std_error = 0.0;
    std::uint64_t n_paths = 0;
    unsigned threads = 0;
    double seconds = 0.0;
};

namespace detail {

constexpr int kBlock = 512;                    // paths per vectorised block
constexpr std::uint64_t kChunk = 1u << 14;     // paths per independent stream

inline std::uint64_t splitmix64(std::uint64_t& x) {
    std::uint64_t z = (x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// xoshiro256** (Blackman & Vigna), seeded through splitmix64.
class Rng {
public:
    Rng(std::uint64_t seed, std::uint64_t stream) {
        std::uint64_t x = seed ^ splitmix64(stream);
        for (auto& w : s_) w = splitmix64(x);
    }
    std::uint64_t next() {
        const std::uint64_t result = rotl(s_[1] * 5, 7) * 9;
        const std::uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }
    // Uniform on the open interval (0, 1).
    double uniform() { return (static_cast<double>(next() >> 11) + 0.5) * 0x1.0p-53; }

private:
    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    std::uint64_t s_[4];
};

// Fill z[0..n) with standard normals by Box-Muller (n even).
inline void fill_normals(Rng& rng, double* z, int n, double* u1, double* u2) {
    const int h = n / 2;
    for (int i = 0; i < h; ++i) {
        u1[i] = rng.uniform();
        u2[i] = rng.uniform();
    }
    constexpr double two_pi = 6.283185307179586;
    for (int i = 0; i < h; ++i) {
        const double rad = std::sqrt(-2.0 * std::log(u1[i]));
        const double th = two_pi * u2[i];
        z[i] = rad * std::cos(th);
        z[i + h] = rad * std::sin(th);
    }
}

// Mean and sum of squared deviations, mergeable across chunks.
struct Moments {
    double n = 0.0, mean = 0.0, m2 = 0.0;
    void add(double x) {
        n += 1.0;
        const double d = x - mean;
        mean += d / n;
        m2 += d * (x - mean);
    }
    void merge(const Moments& o) {
        if (o.n == 0.0) return;
        const double tot = n + o.n, d = o.mean - mean;
        mean += d * o.n / tot;
        m2 += o.m2 + d * d * n * o.n / tot;
        n = tot;
    }
};

inline double vanilla(double x, double K, double phi) { return std::max(phi * (x - K), 0.0); }

template <Style S>
Moments simulate_chunk(const Model& m, const Contract& c, int steps, bool anti,
                       std::uint64_t seed, std::uint64_t chunk, std::uint64_t n_paths) {
    Rng rng(seed, chunk);
    const double dt = c.T / steps;
    const double drift = (m.r - m.q - 0.5 * m.sigma * m.sigma) * dt;
    const double vol = m.sigma * std::sqrt(dt);
    const double disc = std::exp(-m.r * c.T);
    const double phi = c.kind == Kind::Call ? 1.0 : -1.0;
    const bool up = c.barrier_type == BarrierType::UpAndOut || c.barrier_type == BarrierType::UpAndIn;
    const bool knock_out = c.barrier_type == BarrierType::UpAndOut || c.barrier_type == BarrierType::DownAndOut;
    const double log_h = c.barrier > 0.0 ? std::log(c.barrier / m.S0) : 0.0;

    alignas(64) double z[kBlock], u1[kBlock / 2], u2[kBlock / 2];
    alignas(64) double x[kBlock], acc[kBlock], hi[kBlock], lo[kBlock], y[kBlock];
    alignas(64) unsigned char hit[kBlock];

    Moments mom;
    for (std::uint64_t done = 0; done < n_paths; done += kBlock) {
        const int nb = static_cast<int>(std::min<std::uint64_t>(kBlock, n_paths - done));
        const int half = nb / 2;  // nb is even: chunk and block sizes are even
        for (int i = 0; i < nb; ++i) {
            x[i] = 0.0;  // log(S/S0)
            acc[i] = hi[i] = lo[i] = 0.0;
            hit[i] = 0;
        }
        if constexpr (S == Style::Barrier) {
            const bool start_hit = up ? log_h <= 0.0 : log_h >= 0.0;
            for (int i = 0; i < nb; ++i) hit[i] = start_hit;
        }
        for (int t = 0; t < steps; ++t) {
            if (anti) {
                fill_normals(rng, z, half + (half & 1), u1, u2);
                for (int i = 0; i < half; ++i) z[half + i] = -z[i];
            } else {
                fill_normals(rng, z, nb, u1, u2);
            }
            for (int i = 0; i < nb; ++i) {
                x[i] += drift + vol * z[i];
                if constexpr (S == Style::AsianArithmetic) acc[i] += std::exp(x[i]);
                if constexpr (S == Style::AsianGeometric) acc[i] += x[i];
                if constexpr (S == Style::LookbackFixed || S == Style::LookbackFloating) {
                    hi[i] = std::max(hi[i], x[i]);
                    lo[i] = std::min(lo[i], x[i]);
                }
                if constexpr (S == Style::Barrier)
                    hit[i] |= static_cast<unsigned char>(up ? x[i] >= log_h : x[i] <= log_h);
            }
        }
        for (int i = 0; i < nb; ++i) {
            double p;
            if constexpr (S == Style::European) {
                p = vanilla(m.S0 * std::exp(x[i]), c.K, phi);
            } else if constexpr (S == Style::AsianArithmetic) {
                p = vanilla(m.S0 * acc[i] / steps, c.K, phi);
            } else if constexpr (S == Style::AsianGeometric) {
                p = vanilla(m.S0 * std::exp(acc[i] / steps), c.K, phi);
            } else if constexpr (S == Style::Barrier) {
                const bool active = knock_out ? !hit[i] : hit[i];
                p = active ? vanilla(m.S0 * std::exp(x[i]), c.K, phi) : c.rebate;
            } else if constexpr (S == Style::LookbackFixed) {
                p = vanilla(m.S0 * std::exp(phi > 0 ? hi[i] : lo[i]), c.K, phi);
            } else {
                const double last = std::exp(x[i]);
                p = m.S0 * (phi > 0 ? last - std::exp(lo[i]) : std::exp(hi[i]) - last);
            }
            y[i] = disc * p;
        }
        if (anti) {
            for (int i = 0; i < half; ++i) mom.add(0.5 * (y[i] + y[half + i]));
        } else {
            for (int i = 0; i < nb; ++i) mom.add(y[i]);
        }
    }
    return mom;
}

using ChunkFn = Moments (*)(const Model&, const Contract&, int, bool, std::uint64_t,
                            std::uint64_t, std::uint64_t);

inline ChunkFn chunk_function(Style s) {
    switch (s) {
        case Style::European: return simulate_chunk<Style::European>;
        case Style::AsianArithmetic: return simulate_chunk<Style::AsianArithmetic>;
        case Style::AsianGeometric: return simulate_chunk<Style::AsianGeometric>;
        case Style::Barrier: return simulate_chunk<Style::Barrier>;
        case Style::LookbackFixed: return simulate_chunk<Style::LookbackFixed>;
        case Style::LookbackFloating: return simulate_chunk<Style::LookbackFloating>;
    }
    throw std::invalid_argument("unknown option style");
}

}  // namespace detail

inline Result price(const Model& m, const Contract& c, const Config& cfg) {
    if (m.S0 <= 0.0) throw std::invalid_argument("S0 must be positive");
    if (m.sigma < 0.0) throw std::invalid_argument("sigma must be non-negative");
    if (c.T <= 0.0) throw std::invalid_argument("T must be positive");
    if (cfg.n_steps < 1) throw std::invalid_argument("n_steps must be at least 1");
    if (cfg.n_paths < 2) throw std::invalid_argument("n_paths must be at least 2");
    if (c.style == Style::Barrier && c.barrier <= 0.0) throw std::invalid_argument("barrier must be positive");

    const auto t0 = std::chrono::steady_clock::now();
    const std::uint64_t n_paths = cfg.n_paths + (cfg.n_paths & 1);  // keep blocks even
    const int steps = c.style == Style::European ? 1 : cfg.n_steps;
    const std::uint64_t n_chunks = (n_paths + detail::kChunk - 1) / detail::kChunk;
    unsigned threads = cfg.threads ? cfg.threads : std::max(1u, std::thread::hardware_concurrency());
    threads = static_cast<unsigned>(std::min<std::uint64_t>(threads, n_chunks));

    const detail::ChunkFn run = detail::chunk_function(c.style);
    std::vector<detail::Moments> parts(n_chunks);
    std::atomic<std::uint64_t> next{0};
    auto worker = [&] {
        for (std::uint64_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < n_chunks;) {
            const std::uint64_t n = std::min(detail::kChunk, n_paths - k * detail::kChunk);
            parts[k] = run(m, c, steps, cfg.antithetic, cfg.seed, k, n);
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    for (unsigned i = 1; i < threads; ++i) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();

    detail::Moments total;
    for (const auto& p : parts) total.merge(p);

    Result res;
    res.price = total.mean;
    res.std_error = total.n > 1 ? std::sqrt(total.m2 / (total.n - 1) / total.n) : 0.0;
    res.n_paths = n_paths;
    res.threads = threads;
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// Black-Scholes price, for checks in the benchmark.
inline double black_scholes(const Model& m, double K, double T, Kind kind) {
    const double sd = m.sigma * std::sqrt(T);
    const double d1 = (std::log(m.S0 / K) + (m.r - m.q + 0.5 * m.sigma * m.sigma) * T) / sd;
    const double d2 = d1 - sd;
    auto N = [](double v) { return 0.5 * std::erfc(-v / std::sqrt(2.0)); };
    const double fwd = m.S0 * std::exp(-m.q * T), dk = K * std::exp(-m.r * T);
    return kind == Kind::Call ? fwd * N(d1) - dk * N(d2) : dk * N(-d2) - fwd * N(-d1);
}

}  // namespace mcp
