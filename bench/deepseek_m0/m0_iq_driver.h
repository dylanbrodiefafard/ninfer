#pragma once

// Host driver of the IQ expert prototype benches, shared by the sm_120a (CUDA) and gfx1201 (HIP)
// executables. A Backend supplies device memory and the two kernel launches:
//
//   struct Backend {
//       using Buffer = ...;                                  // owning device allocation
//       Buffer alloc(std::size_t bytes);
//       void upload(void* device, const void* host, std::size_t bytes);
//       void download(void* host, const void* device, std::size_t bytes);
//       template <class GateUp, class Down> void launch(const LayerArgs&, bool gate_up, bool down);
//       void synchronize();
//       template <class Body> double time_us(int iterations, Body body); // mean of `iterations`
//       std::string describe();                              // device name and cache sizes
//   };
//
// One layer is E experts at T tokens each: the gate|up kernel writes the A8 intermediate, the down
// kernel the route-weighted FP32 output per (expert, token). A pool of records larger than the
// device's caches is cycled so that every layer reads cold records.

#include "m0_bench.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace m0::bench {

struct LayerArgs {
    const std::uint8_t* const* records; // [E] record base (device), gate|up plane first
    std::size_t down_offset;            // bytes of the gate|up plane
    const void* gate_up_grid;           // GateUp::GridWord[kGridWords] (device)
    const void* down_grid;              // Down::GridWord[kGridWords] (device)
    const std::int8_t* x;               // [E][T][5120]
    const float* xs;                    // [E][T][160]
    std::int8_t* hq;                    // [E][T][2304]
    float* hs;                          // [E][T][72]
    const float* weights;               // [E][T]
    float* y;                           // [E][T][5120]
    float* debug_gate;                  // [E][T][2304] or null (with debug_up and debug_h)
    float* debug_up;
    float* debug_h;
    int experts;
    int tokens;
};

struct IqConfig {
    int experts;
    int pool;
    int distinct;
    int iterations;
    int warmup;
    int repeats;
    double peak_gbps;
    bool check;
    std::uint64_t seed;
};

template <class Backend, class GateUp, class Down>
void run_iq_pair(Backend& gpu, const IqConfig& cfg, const std::vector<int>& token_counts,
                 std::vector<IqResult>& results, bool& checks_ok) {
    const std::string pair             = std::string(GateUp::kName) + "/" + Down::kName;
    constexpr std::size_t kGateUpBytes = gate_up_plane_bytes<GateUp>();
    constexpr std::size_t kDownBytes   = down_plane_bytes<Down>();
    constexpr std::size_t kRecordBytes = kGateUpBytes + kDownBytes;
    std::printf(
        "\n%s: record %zu bytes (gate|up %zu, down %zu), %d experts per layer, pool %d records\n",
        pair.c_str(), kRecordBytes, kGateUpBytes, kDownBytes, cfg.experts, cfg.pool);

    std::mt19937_64 rng(cfg.seed);
    std::vector<Expert<GateUp, Down>> experts;
    experts.reserve(static_cast<std::size_t>(cfg.distinct));
    for (int i = 0; i < cfg.distinct; ++i) { experts.push_back(make_expert<GateUp, Down>(rng)); }

    // Pool slot s holds distinct record s % distinct.
    auto pool        = gpu.alloc(kRecordBytes * static_cast<std::size_t>(cfg.pool));
    auto* pool_bytes = static_cast<std::uint8_t*>(pool.get());
    for (int s = 0; s < cfg.pool; ++s) {
        gpu.upload(pool_bytes + kRecordBytes * s, experts[s % cfg.distinct].record.data(),
                   kRecordBytes);
    }
    const auto gate_up_grid = make_grid<GateUp>();
    const auto down_grid    = make_grid<Down>();
    auto d_gate_up_grid     = gpu.alloc(gate_up_grid.size() * sizeof(gate_up_grid[0]));
    auto d_down_grid        = gpu.alloc(down_grid.size() * sizeof(down_grid[0]));
    gpu.upload(d_gate_up_grid.get(), gate_up_grid.data(),
               gate_up_grid.size() * sizeof(gate_up_grid[0]));
    gpu.upload(d_down_grid.get(), down_grid.data(), down_grid.size() * sizeof(down_grid[0]));

    // Record pointer sets: layer i reads pool slots (i E + e) mod pool, E distinct slots.
    const int sets = cfg.pool;
    std::vector<const std::uint8_t*> pointers(static_cast<std::size_t>(sets) * cfg.experts);
    for (int i = 0; i < sets; ++i) {
        for (int e = 0; e < cfg.experts; ++e) {
            pointers[static_cast<std::size_t>(i) * cfg.experts + e] =
                pool_bytes +
                kRecordBytes * static_cast<std::size_t>((i * cfg.experts + e) % cfg.pool);
        }
    }
    auto d_pointers = gpu.alloc(pointers.size() * sizeof(pointers[0]));
    gpu.upload(d_pointers.get(), static_cast<const void*>(pointers.data()),
               pointers.size() * sizeof(pointers[0]));

    for (const int tokens : token_counts) {
        if (tokens < 1 || tokens > 8) { throw std::invalid_argument("--tokens: 1..8 per expert"); }
        const std::size_t columns = static_cast<std::size_t>(cfg.experts) * tokens;
        std::vector<Activations> x_host;
        std::vector<std::int8_t> x_codes;
        std::vector<float> x_scales;
        std::vector<float> weights(columns);
        std::uniform_real_distribution<float> unit(0.05F, 1.0F);
        for (int e = 0; e < cfg.experts; ++e) {
            x_host.push_back(random_activations(tokens, kHidden, rng));
            x_codes.insert(x_codes.end(), x_host.back().code.begin(), x_host.back().code.end());
            x_scales.insert(x_scales.end(), x_host.back().scale.begin(), x_host.back().scale.end());
        }
        for (auto& w : weights) { w = unit(rng); }
        auto d_x  = gpu.alloc(x_codes.size());
        auto d_xs = gpu.alloc(x_scales.size() * sizeof(float));
        auto d_w  = gpu.alloc(columns * sizeof(float));
        auto d_hq = gpu.alloc(columns * kInter);
        auto d_hs = gpu.alloc(columns * (kInter / kSubK) * sizeof(float));
        auto d_y  = gpu.alloc(columns * kHidden * sizeof(float));
        gpu.upload(d_x.get(), x_codes.data(), x_codes.size());
        gpu.upload(d_xs.get(), x_scales.data(), x_scales.size() * sizeof(float));
        gpu.upload(d_w.get(), weights.data(), columns * sizeof(float));

        LayerArgs args{};
        args.down_offset      = kGateUpBytes;
        args.gate_up_grid     = d_gate_up_grid.get();
        args.down_grid        = d_down_grid.get();
        args.x                = static_cast<const std::int8_t*>(d_x.get());
        args.xs               = static_cast<const float*>(d_xs.get());
        args.hq               = static_cast<std::int8_t*>(d_hq.get());
        args.hs               = static_cast<float*>(d_hs.get());
        args.weights          = static_cast<const float*>(d_w.get());
        args.y                = static_cast<float*>(d_y.get());
        args.experts          = cfg.experts;
        args.tokens           = tokens;
        const auto* sets_base = static_cast<const std::uint8_t* const*>(d_pointers.get());
        const auto launch     = [&](int layer, bool gate_up, bool down) {
            args.records = sets_base + static_cast<std::size_t>(layer % sets) * cfg.experts;
            gpu.template launch<GateUp, Down>(args, gate_up, down);
        };

        if (cfg.check) {
            auto dbg        = gpu.alloc(3 * columns * kInter * sizeof(float));
            args.debug_gate = static_cast<float*>(dbg.get());
            args.debug_up   = args.debug_gate + columns * kInter;
            args.debug_h    = args.debug_up + columns * kInter;
            launch(0, true, true);
            gpu.synchronize();
            args.debug_gate = args.debug_up = args.debug_h = nullptr;
            std::vector<float> h_dbg(3 * columns * kInter);
            std::vector<std::int8_t> h_hq(columns * kInter);
            std::vector<float> h_hs(columns * (kInter / kSubK));
            std::vector<float> h_y(columns * kHidden);
            gpu.download(h_dbg.data(), dbg.get(), h_dbg.size() * sizeof(float));
            gpu.download(h_hq.data(), d_hq.get(), h_hq.size());
            gpu.download(h_hs.data(), d_hs.get(), h_hs.size() * sizeof(float));
            gpu.download(h_y.data(), d_y.get(), h_y.size() * sizeof(float));
            const auto span = [](const auto& v, std::size_t offset, std::size_t width) {
                using Value = typename std::decay_t<decltype(v)>::value_type;
                return std::vector<Value>(v.begin() + static_cast<std::ptrdiff_t>(offset),
                                          v.begin() + static_cast<std::ptrdiff_t>(offset + width));
            };
            VerdictSet set;
            const std::string what  = pair + " T=" + std::to_string(tokens);
            const std::size_t width = static_cast<std::size_t>(tokens) * kInter;
            for (int e = 0; e < cfg.experts; ++e) {
                const std::size_t c0 = static_cast<std::size_t>(e) * tokens;
                GateUpOutputs got;
                got.gate = span(h_dbg, c0 * kInter, width);
                got.up   = span(h_dbg, (columns + c0) * kInter, width);
                got.h    = span(h_dbg, (2 * columns + c0) * kInter, width);
                got.hq   = span(h_hq, c0 * kInter, width);
                got.hs   = span(h_hs, c0 * (kInter / kSubK),
                                static_cast<std::size_t>(tokens) * (kInter / kSubK));
                const std::vector<float> y =
                    span(h_y, c0 * kHidden, static_cast<std::size_t>(tokens) * kHidden);
                const std::vector<float> wv = span(weights, c0, static_cast<std::size_t>(tokens));
                // Slot e of set 0 is pool slot e, which holds distinct expert e % distinct.
                check_expert(set, what, experts[e % cfg.distinct], x_host[e], got, y, wv);
            }
            checks_ok = set.print() && checks_ok;
        }

        int layer = 1;
        for (int i = 0; i < cfg.warmup; ++i) { launch(layer++, true, true); }
        std::vector<double> layer_us;
        std::vector<double> gate_up_us;
        std::vector<double> down_us;
        for (int rep = 0; rep < cfg.repeats; ++rep) {
            layer_us.push_back(gpu.time_us(cfg.iterations, [&]() { launch(layer++, true, true); }));
            gate_up_us.push_back(
                gpu.time_us(cfg.iterations, [&]() { launch(layer++, true, false); }));
            down_us.push_back(gpu.time_us(cfg.iterations, [&]() { launch(layer++, false, true); }));
        }
        const IqResult r{pair,
                         tokens,
                         median(layer_us),
                         median(gate_up_us),
                         median(down_us),
                         static_cast<double>(kRecordBytes) * cfg.experts};
        const auto percent = [&](double bytes, double us) {
            return 100.0 * bytes / (us * 1e3) / cfg.peak_gbps;
        };
        std::printf("  T=%d  layer %8.2f us %7.1f GB/s %5.1f%% | gate|up %8.2f us %5.1f%% | down "
                    "%8.2f us %5.1f%%\n",
                    tokens, r.layer_us, r.layer_bytes / (r.layer_us * 1e3),
                    percent(r.layer_bytes, r.layer_us), r.gate_up_us,
                    percent(static_cast<double>(kGateUpBytes) * cfg.experts, r.gate_up_us),
                    r.down_us, percent(static_cast<double>(kDownBytes) * cfg.experts, r.down_us));
        results.push_back(r);
    }
}

template <class Backend, class GateUp>
void run_iq_down(Backend& gpu, const std::string& down, const IqConfig& cfg,
                 const std::vector<int>& tokens, std::vector<IqResult>& results, bool& ok) {
    if (down == "iq1_m") {
        return run_iq_pair<Backend, GateUp, Iq1M>(gpu, cfg, tokens, results, ok);
    }
    if (down == "iq2_xxs") {
        return run_iq_pair<Backend, GateUp, Iq2Xxs>(gpu, cfg, tokens, results, ok);
    }
    if (down == "iq2_xs") {
        return run_iq_pair<Backend, GateUp, Iq2Xs>(gpu, cfg, tokens, results, ok);
    }
    throw std::invalid_argument("unknown codec " + down);
}

// The bench's main: parses the command line, runs every requested codec pair and prints the
// summary. Returns the process exit status (0 when every check passes).
template <class Backend>
int run_iq_bench(Backend& gpu, int argc, char** argv, double default_peak_gbps) {
    const Options opt(argc, argv);
    if (opt.flag("help")) {
        std::printf(
            "usage: %s [--pairs iq1_m/iq1_m,iq2_xxs/iq2_xxs,iq2_xs/iq2_xs] [--tokens 1,2,3,6]\n"
            "          [--experts 6] [--pool 64] [--distinct 6] [--iterations 50] [--warmup 20]\n"
            "          [--repeats 5] [--peak-gbps %.0f] [--no-check] [--seed N] [--device N]\n"
            "Pairs are gate|up/down codecs: the model's eight pairs or any combination.\n",
            argv[0], default_peak_gbps);
        return 0;
    }
    IqConfig cfg{};
    cfg.experts    = static_cast<int>(opt.integer("experts", 6));
    cfg.pool       = static_cast<int>(opt.integer("pool", 64));
    cfg.distinct   = static_cast<int>(opt.integer("distinct", 6));
    cfg.iterations = static_cast<int>(opt.integer("iterations", 50));
    cfg.warmup     = static_cast<int>(opt.integer("warmup", 20));
    cfg.repeats    = static_cast<int>(opt.integer("repeats", 5));
    cfg.peak_gbps  = opt.real("peak-gbps", default_peak_gbps);
    cfg.check      = !opt.flag("no-check");
    cfg.seed       = static_cast<std::uint64_t>(opt.integer("seed", 20261129));
    if (cfg.experts < 1 || cfg.pool < cfg.experts || cfg.distinct < 1 || cfg.iterations < 1 ||
        cfg.repeats < 1 || cfg.warmup < 0) {
        throw std::invalid_argument(
            "need 1 <= experts <= pool, distinct >= 1, iterations >= 1, repeats >= 1");
    }
    std::printf("%s; peak %.0f GB/s\n", gpu.describe().c_str(), cfg.peak_gbps);
    const std::vector<int> tokens = opt.integers("tokens", {1, 2, 3, 6});
    const std::string pairs       = opt.text("pairs", "iq1_m/iq1_m,iq2_xxs/iq2_xxs,iq2_xs/iq2_xs");
    std::vector<IqResult> results;
    bool checks_ok  = true;
    std::size_t pos = 0;
    while (pos <= pairs.size()) {
        const std::size_t comma = pairs.find(',', pos);
        const std::string item  = pairs.substr(pos, comma - pos);
        const std::size_t slash = item.find('/');
        if (slash == std::string::npos) {
            throw std::invalid_argument("--pairs: expected gate_up/down");
        }
        const std::string gate_up = item.substr(0, slash);
        const std::string down    = item.substr(slash + 1);
        if (gate_up == "iq1_m") {
            run_iq_down<Backend, Iq1M>(gpu, down, cfg, tokens, results, checks_ok);
        } else if (gate_up == "iq2_xxs") {
            run_iq_down<Backend, Iq2Xxs>(gpu, down, cfg, tokens, results, checks_ok);
        } else if (gate_up == "iq2_xs") {
            run_iq_down<Backend, Iq2Xs>(gpu, down, cfg, tokens, results, checks_ok);
        } else {
            throw std::invalid_argument("unknown codec " + gate_up);
        }
        if (comma == std::string::npos) { break; }
        pos = comma + 1;
    }
    const bool rates_ok = print_iq_summary(results, cfg.peak_gbps);
    std::printf("checks %s; exit criterion %s\n",
                cfg.check ? (checks_ok ? "PASS" : "FAIL") : "skipped",
                rates_ok ? "met" : "not met");
    return checks_ok ? 0 : 1;
}

} // namespace m0::bench
