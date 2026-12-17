// C interface to the engine, loaded from Python through ctypes (mcpricer/native.py).
#include <cstdint>
#include <exception>
#include <string>

#include "mcpricer/engine.hpp"

namespace {
thread_local std::string last_error;
}

extern "C" {

// Returns 0 on success; on failure returns -1 and mcp_last_error() explains why.
// out[0] = price, out[1] = standard error, out[2] = wall-clock seconds.
// out_meta[0] = paths simulated, out_meta[1] = threads used.
int mcp_price(double S0, double r, double sigma, double q,
              int style, int kind, double K, double T,
              double barrier, int barrier_type, double rebate,
              std::uint64_t n_paths, int n_steps, int antithetic,
              std::uint64_t seed, unsigned threads,
              double* out, std::uint64_t* out_meta) {
    try {
        if (style < 0 || style > 5) throw std::invalid_argument("unknown option style");
        if (kind < 0 || kind > 1) throw std::invalid_argument("kind must be call (0) or put (1)");
        if (barrier_type < 0 || barrier_type > 3) throw std::invalid_argument("unknown barrier type");
        mcp::Model m{S0, r, sigma, q};
        mcp::Contract c;
        c.style = static_cast<mcp::Style>(style);
        c.kind = static_cast<mcp::Kind>(kind);
        c.K = K;
        c.T = T;
        c.barrier = barrier;
        c.barrier_type = static_cast<mcp::BarrierType>(barrier_type);
        c.rebate = rebate;
        mcp::Config cfg;
        cfg.n_paths = n_paths;
        cfg.n_steps = n_steps;
        cfg.antithetic = antithetic != 0;
        cfg.seed = seed;
        cfg.threads = threads;
        const mcp::Result res = mcp::price(m, c, cfg);
        out[0] = res.price;
        out[1] = res.std_error;
        out[2] = res.seconds;
        out_meta[0] = res.n_paths;
        out_meta[1] = res.threads;
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

const char* mcp_last_error() { return last_error.c_str(); }

unsigned mcp_hardware_threads() { return std::thread::hardware_concurrency(); }

}  // extern "C"
