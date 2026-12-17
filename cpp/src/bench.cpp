// Thread-scaling benchmark: mcpricer_bench [paths] [steps] [max_threads]
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "mcpricer/engine.hpp"

int main(int argc, char** argv) {
    const std::uint64_t paths = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1'000'000;
    const int steps = argc > 2 ? std::atoi(argv[2]) : 252;
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const unsigned max_threads = argc > 3 ? static_cast<unsigned>(std::atoi(argv[3])) : hw;

    const mcp::Model model{100.0, 0.05, 0.2, 0.0};
    struct Case {
        const char* name;
        mcp::Contract contract;
        std::uint64_t paths;
        int steps;
    };
    mcp::Contract euro, asian, barrier;
    asian.style = mcp::Style::AsianArithmetic;
    barrier.style = mcp::Style::Barrier;
    barrier.barrier = 120.0;
    const std::vector<Case> cases = {
        {"European call", euro, paths * 20, 1},
        {"Arithmetic Asian call", asian, paths, steps},
        {"Up-and-out call (H=120)", barrier, paths, steps},
    };

    std::vector<unsigned> counts;
    for (unsigned t = 1; t < max_threads; t *= 2) counts.push_back(t);
    counts.push_back(max_threads);

    std::printf("hardware threads: %u\n", hw);
    std::printf("Black-Scholes European call: %.6f\n", mcp::black_scholes(model, 100.0, 1.0, mcp::Kind::Call));
    for (const auto& cs : cases) {
        std::printf("\n%s: %llu paths x %d steps\n", cs.name,
                    static_cast<unsigned long long>(cs.paths), cs.steps);
        std::printf("%8s %10s %16s %9s %11s %12s %10s\n", "threads", "time [s]",
                    "path-steps/s", "speedup", "efficiency", "price", "s.e.");
        double base = 0.0, first_price = 0.0;
        bool identical = true;
        for (unsigned t : counts) {
            mcp::Config cfg;
            cfg.n_paths = cs.paths;
            cfg.n_steps = cs.steps;
            cfg.threads = t;
            mcp::price(model, cs.contract, cfg);  // warm-up
            const mcp::Result r = mcp::price(model, cs.contract, cfg);
            if (t == counts.front()) {
                base = r.seconds;
                first_price = r.price;
            }
            identical = identical && r.price == first_price;
            const double rate = static_cast<double>(r.n_paths) * cs.steps / r.seconds;
            std::printf("%8u %10.3f %16.3e %8.2fx %10.0f%% %12.6f %10.6f\n", r.threads, r.seconds,
                        rate, base / r.seconds, 100.0 * base / r.seconds / r.threads, r.price,
                        r.std_error);
        }
        std::printf("prices identical across thread counts: %s\n", identical ? "yes" : "NO");
    }
    return 0;
}
