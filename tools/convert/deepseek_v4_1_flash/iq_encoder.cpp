// Encoder from FP32 rows to the GGUF blocks of IQ1_M, IQ2_XXS and IQ2_XS
// (docs/maintainer/tensor-formats.md Section 3.6). `iq_encode.py` compiles this file and calls
// `ninfer_iq_encode`. For a row x and its encoding x' it minimizes the output error e^T H e of
// e = x' - x, where H = S R S is the second moment of the inputs: S^2 = diag(w) holds the
// importance of each column and R the correlation of the columns.
//
// Feedback. R = L D L^T with L unit lower triangular, so
//
//     e^T H e = sum over k of D_k (s_k e_k + sum over j > k of L_jk s_j e_j)^2.
//
// Columns are encoded from the last to the first. When the errors after column k are known, the
// second term is a known shift of column k: the encoder aims at x_k minus that shift, so later
// errors cancel in the output, and weighs what remains by D_k, the part of column k's input that
// the later columns do not predict. A group of eight is encoded at once; its columns are weighted
// by the diagonal of the group's block of the conditional second moment.
//
// A block of 256 weights is d * m * v: a super-block scale d, an odd multiplier m = 2 l + 1 per
// unit (32 weights in IQ2_XXS, 16 otherwise) and, per group of eight weights, a value vector v from
// the codebook. For a group and a scale s, the error of codebook entry i is
//
//     sum(w x^2) - 2 s A[i] + s^2 B[i],   A[i] = sum(w x v_i),   B[i] = sum(w v_i^2),
//
// with s = d m for IQ1_M (v = grid value plus the shift of 1/8 or -1/8) and s = d m / 8 for IQ2,
// so one pass over A and B finds the best entry for any scale without an approximation. IQ2 signs
// follow the source; a group with an odd number of negative weights must flip one more, and
// flipping weight j costs 4 s w_j |x_j| v_ij, which lowers A[i] by 2 min_j(w_j |x_j| v_ij). The
// optimal sign choice is therefore part of A.
//
// The search per block:
//   1. For every group, find the best entry at kProbes scales around the unit's expected scale.
//      Those entries are the group's candidates.
//   2. Tabulate each unit's error with its candidates on a geometric scale lattice. A super-block
//      scale on the lattice then costs one table lookup per unit and level; scan them all.
//   3. Refine the kStarts best super-block scales: choose levels and candidates, solve for the
//      least-squares scale, repeat.
//   4. Search the whole codebook at those scales and solve for the super-block scale once more.
//   5. Encode the groups from last to first at that scale, each with a search of the whole codebook
//      after the errors of the groups behind it have been carried into its target.
//
// The result does not depend on the thread count or the instruction set: threads share no
// floating-point state, only correctly rounded IEEE operations are used, and the file must be
// compiled with -ffp-contract=off.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <system_error>
#include <thread>
#include <vector>

namespace {

constexpr int kBlockWeights = 256;
constexpr int kGroups       = 32;
constexpr int kGroupWeights = 8;
constexpr int kLanes        = 16;
constexpr float kInfinity   = std::numeric_limits<float>::infinity();

constexpr int kProbes               = 8; // Candidate scales per unit, a quarter octave apart.
constexpr int kProbesPerOctave      = 4;
constexpr int kStarts               = 3; // Super-block scales refined per block.
constexpr int kRefinements          = 6; // Upper bound; refinement stops when the scale settles.
constexpr std::int64_t kRowsPerTask = 64;

constexpr int kLatticePerOctave = 16;
constexpr int kLatticeOctaves = 64; // From 2^-48 up to 2^16, in units of a block's largest weight.
constexpr int kLatticePoints  = kLatticePerOctave * kLatticeOctaves;
constexpr int kLatticeZero    = 48 * kLatticePerOctave;
constexpr int kTablePoints    = 64; // Lattice points per unit table: four octaves.

using Vec    = float __attribute__((vector_size(64)));
using IntVec = std::int32_t __attribute__((vector_size(64)));

inline Vec splat(float value) { return Vec{} + value; }

// 2^(i / kLatticePerOctave) built from square roots, which unlike exp2 are correctly rounded.
std::array<float, kLatticePoints> make_lattice() {
    std::array<double, kLatticePerOctave> step{};
    const double root = std::sqrt(std::sqrt(std::sqrt(std::sqrt(2.0))));
    static_assert(kLatticePerOctave == 16);
    step[0] = 1.0;
    for (int i = 1; i < kLatticePerOctave; ++i) step[i] = step[i - 1] * root;
    std::array<float, kLatticePoints> lattice{};
    for (int i = 0; i < kLatticePoints; ++i) {
        const int octave = i / kLatticePerOctave - kLatticeZero / kLatticePerOctave;
        lattice[i]       = static_cast<float>(std::ldexp(step[i % kLatticePerOctave], octave));
    }
    return lattice;
}

const std::array<float, kLatticePoints> kLattice = make_lattice();

// The lattice point nearest from below, clamped to the lattice.
int lattice_index(float scale) {
    const auto above = std::upper_bound(kLattice.begin(), kLattice.end(), scale);
    return static_cast<int>(std::max<std::ptrdiff_t>(above - kLattice.begin() - 1, 0));
}

struct Iq1M {
    static constexpr int kGridEntries     = 2048;
    static constexpr int kEntries         = 4096; // Grid entries with shift +1/8, then with -1/8.
    static constexpr int kUnitGroups      = 2;
    static constexpr int kLevels          = 8;
    static constexpr int kBytes           = 56;
    static constexpr bool kSigned         = true;  // Entries carry their own signs.
    static constexpr float kExpectedScale = 1.25F; // Unit scale over the unit's weighted RMS.
    static constexpr float kDivisor       = 1;     // A unit's scale is d (2 l + 1) / kDivisor.
};

struct Iq2Xxs {
    static constexpr int kGridEntries     = 256;
    static constexpr int kEntries         = 256;
    static constexpr int kUnitGroups      = 4;
    static constexpr int kLevels          = 16;
    static constexpr int kBytes           = 66;
    static constexpr bool kSigned         = false;
    static constexpr float kExpectedScale = 1.0F / 19.0F;
    static constexpr float kDivisor       = 8;
};

struct Iq2Xs {
    static constexpr int kGridEntries     = 512;
    static constexpr int kEntries         = 512;
    static constexpr int kUnitGroups      = 2;
    static constexpr int kLevels          = 16;
    static constexpr int kBytes           = 74;
    static constexpr bool kSigned         = false;
    static constexpr float kExpectedScale = 1.0F / 19.0F;
    static constexpr float kDivisor       = 8;
};

void store16(std::uint8_t* out, std::uint16_t value) { std::memcpy(out, &value, sizeof(value)); }

float to_half(float value) { return static_cast<float>(static_cast<_Float16>(value)); }

std::uint16_t half_bits(float value) {
    return std::bit_cast<std::uint16_t>(static_cast<_Float16>(value));
}

// The indices, seven-bit sign words, levels and FP16 super-block scale of one block.
struct Choice {
    std::array<int, kGroups> entry{};
    std::array<unsigned, kGroups> signs{};
    std::array<int, kGroups / 2> level{};
    float d = 0;
};

void pack(Iq2Xxs, const Choice& c, std::uint8_t* out) {
    store16(out, half_bits(c.d));
    for (int unit = 0; unit < kGroups / 4; ++unit) {
        std::uint32_t word = static_cast<std::uint32_t>(c.level[unit]) << 28;
        for (int g = 0; g < 4; ++g) {
            out[2 + 8 * unit + g] = static_cast<std::uint8_t>(c.entry[4 * unit + g]);
            word |= static_cast<std::uint32_t>(c.signs[4 * unit + g]) << (7 * g);
        }
        std::memcpy(out + 2 + 8 * unit + 4, &word, sizeof(word));
    }
}

void pack(Iq2Xs, const Choice& c, std::uint8_t* out) {
    store16(out, half_bits(c.d));
    for (int g = 0; g < kGroups; ++g) {
        store16(out + 2 + 2 * g, static_cast<std::uint16_t>(c.entry[g] | (c.signs[g] << 9)));
    }
    for (int pair = 0; pair < kGroups / 4; ++pair) {
        out[66 + pair] =
            static_cast<std::uint8_t>(c.level[2 * pair] | (c.level[2 * pair + 1] << 4));
    }
}

void pack(Iq1M, const Choice& c, std::uint8_t* out) {
    std::memset(out, 0, Iq1M::kBytes);
    std::array<unsigned, 4> words{};
    for (int g = 0; g < kGroups; ++g) {
        const unsigned index = static_cast<unsigned>(c.entry[g]) % Iq1M::kGridEntries;
        const unsigned shift = c.entry[g] >= Iq1M::kGridEntries ? 8U : 0U;
        out[g]               = static_cast<std::uint8_t>(index & 255U);
        out[32 + g / 2] |= static_cast<std::uint8_t>(((index >> 8) | shift) << (4 * (g % 2)));
    }
    for (int unit = 0; unit < kGroups / 2; ++unit) {
        words[unit / 4] |= static_cast<unsigned>(c.level[unit]) << (3 * (unit % 4));
    }
    const unsigned d = half_bits(c.d);
    for (int i = 0; i < 4; ++i) {
        words[i] |= ((d >> (4 * i)) & 15U) << 12;
        store16(out + 48 + 2 * i, static_cast<std::uint16_t>(words[i]));
    }
}

// A matrix to encode. `grid` is [8][kGridEntries] FP32, 64-byte aligned: value j of every entry.
struct Problem {
    const float* grid;
    const float* rows;       // [row_count][columns]
    const float* importance; // [columns]
    const float* factor;     // [columns][columns]: L below and D on the diagonal.
    std::int64_t row_count;
    std::int64_t columns;
    std::uint8_t* out; // [row_count][columns / 256][kBytes]
};

// A row's x^T H x and x^T H x', whose ratio is the systematic change of the row's output.
struct Gain {
    double source  = 0;
    double overlap = 0;
};

// Rows and columns of L that belong to one block.
using BlockFactor = std::array<std::array<float, kBlockWeights>, kBlockWeights>;

template <class Format>
class BlockEncoder {
public:
    explicit BlockEncoder(const float* grid) : grid_(reinterpret_cast<const Vec*>(grid)) {}

    // Fix the importances of the blocks that follow. Columns without any importance weigh alike.
    void set_importance(const float* importance) {
        float sum = 0;
        for (int i = 0; i < kBlockWeights; ++i) sum += importance[i];
        const float unit = sum > 0 ? kBlockWeights / sum : 0;
        for (int i = 0; i < kBlockWeights; ++i) weight_[i] = sum > 0 ? importance[i] * unit : 1.0F;
        for (int g = 0; g < kGroups; ++g) fill_energy(g);
    }

    // Encode `source` aiming at `target`, its shift by the errors of the later blocks. `root` holds
    // S and `factor` the block's diagonal part of L. `error` receives S e.
    Choice encode(const float* source, const float* target, const float* root,
                  const BlockFactor& factor, float* error) {
        Choice choice;
        const float peak = load(target);
        if (peak == 0) {
            for (int i = 0; i < kBlockWeights; ++i) error[i] = -source[i] * root[i];
            return choice;
        }
        float d = refine(choice);
        Fit fit;
        for (int g = 0; g < kGroups; ++g) fit += choose(g, d, choice);
        if (fit.overlap > 0 && fit.energy > 0) d = fit.overlap / fit.energy;
        // The errors carried on are those of the stored FP16 scale.
        choice.d = to_half(Format::kDivisor * d * peak);
        d        = choice.d / Format::kDivisor / peak;
        // sum over j of L_jk S_j (x'_j - target_j) for the finished groups j of this block.
        std::array<float, kBlockWeights> pending{};
        for (int g = kGroups - 1; g >= 0; --g) {
            const int first = kGroupWeights * g;
            std::array<float, kGroupWeights> shift{};
            for (int k = kGroupWeights - 1; k >= 0; --k) {
                float value = pending[first + k];
                for (int j = k + 1; j < kGroupWeights; ++j) {
                    value -= factor[first + j][first + k] * shift[j];
                }
                shift[k]      = value;
                x_[first + k] = (target[first + k] - value / root[first + k]) / peak;
            }
            fill_overlap(g);
            choose(g, d, choice);
            const std::array<float, kGroupWeights> value = decode(g, choice);
            for (int k = 0; k < kGroupWeights; ++k) {
                const int j        = first + k;
                error[j]           = (value[k] - source[j]) * root[j];
                const float missed = (value[k] - target[j]) * root[j];
                for (int i = 0; i < first; ++i) pending[i] += missed * factor[j][i];
            }
        }
        return choice;
    }

private:
    static constexpr int kUnits       = kGroups / Format::kUnitGroups;
    static constexpr int kVectors     = Format::kEntries / kLanes;
    static constexpr int kGridVectors = Format::kGridEntries / kLanes;
    using Table                       = std::array<Vec, kVectors>;

    struct Candidates {
        std::array<float, kProbes> overlap;
        std::array<float, kProbes> energy;
    };

    // The least-squares terms of a scale: sum(w x v) and sum(w v^2) at multiplier v.
    struct Fit {
        float overlap = 0;
        float energy  = 0;

        Fit& operator+=(const Fit& other) {
            overlap += other.overlap;
            energy += other.energy;
            return *this;
        }
    };

    // Take a block's target, run steps 1 and 2, and return its largest magnitude.
    float load(const float* x) {
        float peak = 0;
        for (int i = 0; i < kBlockWeights; ++i) peak = std::max(peak, std::fabs(x[i]));
        if (peak == 0) return 0;
        for (int i = 0; i < kBlockWeights; ++i) x_[i] = x[i] / peak;
        for (int unit = 0; unit < kUnits; ++unit) probe(unit);
        return peak;
    }

    // One group of steps 4 and 5 at d / kDivisor = `d` and the chosen level.
    Fit choose(int g, float d, Choice& choice) const {
        const auto multiplier = static_cast<float>(2 * choice.level[g / Format::kUnitGroups] + 1);
        const std::array<float, 1> scale{d * multiplier};
        const int entry = search(g, scale)[0];
        choice.entry[g] = entry;
        if constexpr (!Format::kSigned) choice.signs[g] = signs(g, entry);
        return {multiplier * at(overlap_[g], entry),
                multiplier * multiplier * at(energy_[g], entry)};
    }

    // The decoded weights of group g.
    std::array<float, kGroupWeights> decode(int g, const Choice& choice) const {
        const auto* grid        = reinterpret_cast<const float*>(grid_);
        const auto multiplier   = static_cast<float>(2 * choice.level[g / Format::kUnitGroups] + 1);
        const float scale       = choice.d * multiplier / Format::kDivisor;
        const int entry         = choice.entry[g];
        const unsigned parity   = static_cast<unsigned>(std::popcount(choice.signs[g])) & 1U;
        const unsigned negative = choice.signs[g] | (parity << 7);
        std::array<float, kGroupWeights> value{};
        for (int j = 0; j < kGroupWeights; ++j) {
            const float code = grid[j * Format::kGridEntries + entry % Format::kGridEntries];
            if constexpr (Format::kSigned) {
                value[j] = scale * (code + (entry < Format::kGridEntries ? 0.125F : -0.125F));
            } else {
                value[j] = ((negative >> j) & 1U) != 0 ? -scale * code : scale * code;
            }
        }
        return value;
    }

    static float at(const Table& table, int entry) { return table[entry / kLanes][entry % kLanes]; }

    // energy_[g][i] = B[i].
    void fill_energy(int g) {
        const float* w = &weight_[kGroupWeights * g];
        float sum      = 0;
        for (int j = 0; j < kGroupWeights; ++j) sum += w[j];
        for (int i = 0; i < kGridVectors; ++i) {
            Vec square{};
            Vec linear{};
            for (int j = 0; j < kGroupWeights; ++j) {
                const Vec v = grid_[j * kGridVectors + i];
                square += w[j] * v * v;
                linear += w[j] * v;
            }
            if constexpr (Format::kSigned) {
                energy_[g][i]                = square + linear * 0.25F + sum / 64;
                energy_[g][i + kGridVectors] = square - linear * 0.25F + sum / 64;
            } else {
                energy_[g][i] = square;
            }
        }
    }

    // overlap_[g][i] = A[i], with the cost of the parity flip folded in.
    void fill_overlap(int g) {
        const float* w = &weight_[kGroupWeights * g];
        const float* x = &x_[kGroupWeights * g];
        std::array<float, kGroupWeights> wx{};
        float sum = 0;
        bool odd  = false;
        for (int j = 0; j < kGroupWeights; ++j) {
            odd ^= !Format::kSigned && x[j] < 0;
            wx[j] = w[j] * (Format::kSigned ? x[j] : std::fabs(x[j]));
            sum += wx[j];
        }
        for (int i = 0; i < kGridVectors; ++i) {
            Vec total{};
            Vec least = splat(kInfinity);
            for (int j = 0; j < kGroupWeights; ++j) {
                const Vec term = wx[j] * grid_[j * kGridVectors + i];
                total += term;
                least = term < least ? term : least;
            }
            if constexpr (Format::kSigned) {
                overlap_[g][i]                = total + sum / 8;
                overlap_[g][i + kGridVectors] = total - sum / 8;
            } else {
                overlap_[g][i] = odd ? total - 2 * least : total;
            }
        }
    }

    // The best entry of group g at each scale; the lowest entry on a tie. s B - 2 A orders the
    // entries as s^2 B - 2 s A does.
    template <std::size_t N>
    std::array<int, N> search(int g, const std::array<float, N>& scales) const {
        std::array<Vec, N> best;
        std::array<IntVec, N> entry{};
        best.fill(splat(kInfinity));
        IntVec index{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        for (int i = 0; i < kVectors; ++i) {
            const Vec twice = overlap_[g][i] + overlap_[g][i];
            for (std::size_t n = 0; n < N; ++n) {
                const Vec cost      = scales[n] * energy_[g][i] - twice;
                const IntVec better = cost < best[n];
                best[n]             = better ? cost : best[n];
                entry[n]            = better ? index : entry[n];
            }
            index += kLanes;
        }
        std::array<int, N> result{};
        for (std::size_t n = 0; n < N; ++n) {
            int lane = 0;
            for (int k = 1; k < kLanes; ++k) {
                if (best[n][k] < best[n][lane] ||
                    (best[n][k] == best[n][lane] && entry[n][k] < entry[n][lane])) {
                    lane = k;
                }
            }
            result[n] = entry[n][lane];
        }
        return result;
    }

    // The group's candidate with the least error at `scale`, and that error less sum(w x^2).
    std::pair<int, float> best_candidate(int g, float scale) const {
        int best    = 0;
        float least = kInfinity;
        for (int n = 0; n < kProbes; ++n) {
            const float cost =
                scale * (scale * candidates_[g].energy[n] - 2 * candidates_[g].overlap[n]);
            if (cost < least) {
                least = cost;
                best  = n;
            }
        }
        return {best, least};
    }

    float unit_error(int unit, float scale) const {
        float error = 0;
        for (int g = unit * Format::kUnitGroups; g < (unit + 1) * Format::kUnitGroups; ++g) {
            error += best_candidate(g, scale).second;
        }
        return error;
    }

    // Steps 1 and 2 for one unit.
    void probe(int unit) {
        constexpr int kUnitWeights = Format::kUnitGroups * kGroupWeights;
        float energy               = 0;
        float weight               = 0;
        for (int i = unit * kUnitWeights; i < (unit + 1) * kUnitWeights; ++i) {
            energy += weight_[i] * x_[i] * x_[i];
            weight += weight_[i];
        }
        const float rms  = weight > 0 ? std::sqrt(energy / weight) : 0;
        const int center = std::clamp(lattice_index(rms * Format::kExpectedScale), kTablePoints / 2,
                                      kLatticePoints - kTablePoints);
        first_[unit]     = center - kTablePoints / 2;
        std::array<float, kProbes> scales{};
        constexpr int kStep = kLatticePerOctave / kProbesPerOctave;
        for (int n = 0; n < kProbes; ++n) {
            scales[n] = kLattice[center + kStep * n - kStep * (kProbes - 1) / 2];
        }
        for (int g = unit * Format::kUnitGroups; g < (unit + 1) * Format::kUnitGroups; ++g) {
            fill_overlap(g);
            const std::array<int, kProbes> entries = search(g, scales);
            for (int n = 0; n < kProbes; ++n) {
                candidates_[g].overlap[n] = at(overlap_[g], entries[n]);
                candidates_[g].energy[n]  = at(energy_[g], entries[n]);
            }
        }
        for (int p = 0; p < kTablePoints; ++p) {
            table_[unit][p] = unit_error(unit, kLattice[first_[unit] + p]);
        }
    }

    // Step 3: the levels and d / kDivisor of the best refined super-block scale.
    float refine(Choice& choice) const {
        std::array<int, Format::kLevels> offset{};
        for (int level = 0; level < Format::kLevels; ++level) {
            offset[level] = lattice_index(static_cast<float>(2 * level + 1)) - kLatticeZero;
        }
        const auto [low, high] = std::minmax_element(first_.begin(), first_.end());
        const int begin = std::max(*low + kTablePoints / 2 - offset.back() - kLatticePerOctave, 0);
        const int end   = std::min(*high + kTablePoints, kLatticePoints);
        std::array<std::pair<float, int>, kStarts> starts;
        starts.fill({kInfinity, begin});
        for (int p = begin; p < end; ++p) {
            float error = 0;
            for (int unit = 0; unit < kUnits; ++unit) {
                float least = 0; // Every level outside the table is far from the unit's scale.
                for (const int step : offset) {
                    const int index = p + step - first_[unit];
                    if (index >= kTablePoints) break;
                    if (index >= 0) least = std::min(least, table_[unit][index]);
                }
                error += least;
            }
            if (error < starts.back().first) {
                starts.back() = {error, p};
                std::sort(starts.begin(), starts.end());
            }
        }
        float best_error = kInfinity;
        float best_scale = kLattice[starts[0].second];
        for (const auto& [error, point] : starts) {
            if (error == kInfinity) continue;
            float d = kLattice[point];
            for (int pass = 0; pass < kRefinements; ++pass) {
                const Refinement next = assign(d);
                if (next.error < best_error) {
                    best_error = next.error;
                    best_scale = d;
                    std::copy(next.level.begin(), next.level.end(), choice.level.begin());
                }
                if (!(next.scale > 0) || std::fabs(next.scale - d) < 1e-4F * d) break;
                d = next.scale;
            }
        }
        return best_scale;
    }

    struct Refinement {
        float error = 0;
        float scale = 0; // Least-squares d / kDivisor for the levels and candidates chosen at `d`.
        std::array<int, kUnits> level{};
    };

    Refinement assign(float d) const {
        Refinement result;
        float overlap = 0;
        float energy  = 0;
        for (int unit = 0; unit < kUnits; ++unit) {
            float least = kInfinity;
            for (int level = 0; level < Format::kLevels; ++level) {
                const float error = unit_error(unit, d * static_cast<float>(2 * level + 1));
                if (error < least) {
                    least              = error;
                    result.level[unit] = level;
                }
            }
            result.error += least;
            const auto multiplier = static_cast<float>(2 * result.level[unit] + 1);
            for (int g = unit * Format::kUnitGroups; g < (unit + 1) * Format::kUnitGroups; ++g) {
                const int n = best_candidate(g, d * multiplier).first;
                overlap += multiplier * candidates_[g].overlap[n];
                energy += multiplier * multiplier * candidates_[g].energy[n];
            }
        }
        if (overlap > 0 && energy > 0) result.scale = overlap / energy;
        return result;
    }

    // The seven stored sign bits of group g; the decoder derives bit 7 from their parity.
    unsigned signs(int g, int entry) const {
        const float* w    = &weight_[kGroupWeights * g];
        const float* x    = &x_[kGroupWeights * g];
        const auto* grid  = reinterpret_cast<const float*>(grid_);
        unsigned negative = 0;
        int cheapest      = 0;
        float least       = kInfinity;
        for (int j = 0; j < kGroupWeights; ++j) {
            if (x[j] < 0) negative |= 1U << j;
            const float cost = w[j] * std::fabs(x[j]) * grid[j * Format::kGridEntries + entry];
            if (cost < least) {
                least    = cost;
                cheapest = j;
            }
        }
        if (std::popcount(negative) % 2 != 0) negative ^= 1U << cheapest;
        return negative & 127U;
    }

    const Vec* grid_;
    std::array<float, kBlockWeights> weight_{};
    std::array<float, kBlockWeights> x_{}; // The block over its largest magnitude.
    std::array<Table, kGroups> energy_{};
    std::array<Table, kGroups> overlap_{};
    std::array<Candidates, kGroups> candidates_{};
    std::array<int, kUnits> first_{}; // Lattice index of each table's first point.
    std::array<std::array<float, kTablePoints>, kUnits> table_{};
};

// Runs task(index, state) for index in [0, count) on `threads` threads, each with its own state.
template <class MakeState, class Task>
void parallel_for(std::int64_t count, int threads, MakeState make_state, Task task) {
    std::atomic<std::int64_t> next{0};
    std::atomic<bool> failed{false};
    const auto work = [&] {
        try {
            auto state = make_state();
            for (std::int64_t i; !failed && (i = next.fetch_add(1)) < count;) task(i, state);
        } catch (const std::bad_alloc&) { failed = true; }
    };
    {
        std::vector<std::jthread> pool;
        for (int i = 1; i < threads; ++i) pool.emplace_back(work);
        work();
    }
    if (failed) throw std::bad_alloc();
}

// Stretch a row's scales so that x^T H x' = x^T H x and write its blocks. The least-squares codes
// are shorter than their source by the energy they miss; the losses of gate, up and down would
// multiply in the expert's output.
template <class Format>
void write_row(const Problem& problem, std::int64_t row, const Gain& gain, Choice* choices) {
    const std::int64_t blocks = problem.columns / kBlockWeights;
    const double stretch      = gain.overlap > 0 ? gain.source / gain.overlap : 1;
    for (std::int64_t b = 0; b < blocks; ++b) {
        choices[b].d = static_cast<float>(choices[b].d * stretch);
        pack(Format{}, choices[b],
             problem.out + (row * blocks + b) * static_cast<std::int64_t>(Format::kBytes));
    }
}

// What the encoder derives from the importances and the factor once per matrix.
struct Conditioning {
    explicit Conditioning(const Problem& problem)
        : root(static_cast<std::size_t>(problem.columns)),
          weight(static_cast<std::size_t>(problem.columns)),
          blocks(static_cast<std::size_t>(problem.columns / kBlockWeights)) {
        const std::int64_t columns = problem.columns;
        // Every column needs a finite share of the feedback; far below the mean it has no effect.
        double sum = 0;
        for (std::int64_t k = 0; k < columns; ++k) sum += problem.importance[k];
        const auto floor = static_cast<float>(sum > 0 ? 1e-9 * sum / columns : 1);
        for (std::int64_t k = 0; k < columns; ++k) {
            const float importance = std::max(problem.importance[k], floor);
            root[k]                = std::sqrt(importance);
            // Diagonal of L_gg D_g L_gg^T for the group g of column k.
            float variance = problem.factor[k * columns + k];
            for (std::int64_t m = k / kGroupWeights * kGroupWeights; m < k; ++m) {
                const float l = problem.factor[k * columns + m];
                variance += l * l * problem.factor[m * columns + m];
            }
            weight[k] = importance * variance;
        }
        for (std::int64_t k = 0; k < columns; ++k) {
            const std::int64_t first = k / kBlockWeights * kBlockWeights;
            std::copy_n(problem.factor + k * columns + first, kBlockWeights,
                        blocks[k / kBlockWeights][k - first].begin());
        }
    }

    std::vector<float> root;   // S
    std::vector<float> weight; // The groups' weights: S^2 times the conditional second moment.
    std::vector<BlockFactor> blocks;
};

// accumulated[r][k] += sum over j of errors[r][j] L[first + j][k] for k < first.
void carry(const Problem& problem, std::int64_t first, std::int64_t count,
           const std::vector<float>& errors, std::vector<float>& accumulated) {
    constexpr int kVectors       = 4;
    constexpr int kTile          = kVectors * kLanes;
    constexpr std::int64_t kRows = 4;
    static_assert(kBlockWeights % kTile == 0 && kRowsPerTask % kRows == 0);
    using Tile = std::array<Vec, kVectors>;
    std::array<Tile, kBlockWeights> l;
    for (std::int64_t k = 0; k < first; k += kTile) {
        for (int j = 0; j < kBlockWeights; ++j) {
            std::memcpy(l[j].data(), problem.factor + (first + j) * problem.columns + k,
                        sizeof(Tile));
        }
        // Rows past `count` are padding of the buffers.
        for (std::int64_t r = 0; r < count; r += kRows) {
            std::array<Tile, kRows> sum;
            for (int i = 0; i < kRows; ++i) {
                std::memcpy(sum[i].data(), accumulated.data() + (r + i) * problem.columns + k,
                            sizeof(Tile));
            }
            const float* error = errors.data() + r * kBlockWeights;
            for (int j = 0; j < kBlockWeights; ++j) {
                for (int i = 0; i < kRows; ++i) {
                    for (int v = 0; v < kVectors; ++v) {
                        sum[i][v] += error[i * kBlockWeights + j] * l[j][v];
                    }
                }
            }
            for (int i = 0; i < kRows; ++i) {
                std::memcpy(accumulated.data() + (r + i) * problem.columns + k, sum[i].data(),
                            sizeof(Tile));
            }
        }
    }
}

// values[k] += sum over j > k of L_jk values[j] within the block: L^T of the block.
void multiply(const BlockFactor& factor, float* values) {
    for (int j = 0; j < kBlockWeights; ++j) {
        for (int k = 0; k < j; ++k) values[k] += values[j] * factor[j][k];
    }
}

// Add the block's terms of x^T H x and x^T H x' = x^T H x + x^T H e, each a sum over the columns of
// D_k (L^T S x)_k times (L^T S x)_k or (L^T S e)_k. `sources` receives S x.
void add_gain(const Problem& problem, std::int64_t first, const float* root,
              const BlockFactor& factor, const float* source, const float* error,
              const float* later_errors, const float* later_sources, float* sources, Gain& gain) {
    std::array<float, kBlockWeights> x{};
    std::array<float, kBlockWeights> e{};
    for (int k = 0; k < kBlockWeights; ++k) {
        x[k] = sources[k] = source[k] * root[k];
        e[k]              = error[k];
    }
    multiply(factor, x.data());
    multiply(factor, e.data());
    for (int k = 0; k < kBlockWeights; ++k) {
        const double u        = static_cast<double>(x[k]) + later_sources[k];
        const double v        = static_cast<double>(e[k]) + later_errors[k];
        const double variance = problem.factor[(first + k) * problem.columns + first + k];
        gain.source += variance * u * u;
        gain.overlap += variance * u * (u + v);
    }
}

template <class Format>
void encode_rows(const Problem& problem, int threads) {
    const std::int64_t columns = problem.columns;
    const std::int64_t blocks  = columns / kBlockWeights;
    const std::int64_t bands   = (problem.row_count + kRowsPerTask - 1) / kRowsPerTask;
    const Conditioning conditioning(problem);
    constexpr auto kRows = static_cast<std::size_t>(kRowsPerTask);

    struct State {
        std::unique_ptr<BlockEncoder<Format>> encoder;
        std::vector<Choice> choices;
        std::vector<float> error_sum;  // [row][column]: errors of the later blocks times L.
        std::vector<float> source_sum; // The same for S x.
        std::vector<float> errors;     // [row][kBlockWeights]: S e of the current block.
        std::vector<float> sources;    // S x of the current block.
        std::vector<Gain> gains;
    };

    parallel_for(
        bands, threads,
        [&] {
            const auto wide = kRows * static_cast<std::size_t>(columns);
            return State{std::make_unique<BlockEncoder<Format>>(problem.grid),
                         std::vector<Choice>(kRows * static_cast<std::size_t>(blocks)),
                         std::vector<float>(wide),
                         std::vector<float>(wide),
                         std::vector<float>(kRows * kBlockWeights),
                         std::vector<float>(kRows * kBlockWeights),
                         {}};
        },
        [&](std::int64_t band, State& state) {
            const std::int64_t begin = band * kRowsPerTask;
            const std::int64_t count = std::min(kRowsPerTask, problem.row_count - begin);
            std::ranges::fill(state.error_sum, 0.0F);
            std::ranges::fill(state.source_sum, 0.0F);
            state.gains.assign(static_cast<std::size_t>(count), {});
            for (std::int64_t b = blocks - 1; b >= 0; --b) {
                const std::int64_t first  = b * kBlockWeights;
                const float* root         = conditioning.root.data() + first;
                const BlockFactor& factor = conditioning.blocks[static_cast<std::size_t>(b)];
                state.encoder->set_importance(conditioning.weight.data() + first);
                for (std::int64_t r = 0; r < count; ++r) {
                    const float* source = problem.rows + (begin + r) * columns + first;
                    const float* later  = state.error_sum.data() + r * columns + first;
                    // Solve L_bb^T shift = later, so that aiming at x - shift / S cancels it.
                    std::array<float, kBlockWeights> shift{};
                    std::copy_n(later, kBlockWeights, shift.begin());
                    for (int j = kBlockWeights - 1; j > 0; --j) {
                        for (int k = 0; k < j; ++k) shift[k] -= shift[j] * factor[j][k];
                    }
                    std::array<float, kBlockWeights> target{};
                    for (int k = 0; k < kBlockWeights; ++k) {
                        target[k] = source[k] - shift[k] / root[k];
                    }
                    float* error = state.errors.data() + r * kBlockWeights;
                    state.choices[r * blocks + b] =
                        state.encoder->encode(source, target.data(), root, factor, error);
                    add_gain(problem, first, root, factor, source, error, later,
                             state.source_sum.data() + r * columns + first,
                             state.sources.data() + r * kBlockWeights, state.gains[r]);
                }
                carry(problem, first, count, state.errors, state.error_sum);
                carry(problem, first, count, state.sources, state.source_sum);
            }
            for (std::int64_t r = 0; r < count; ++r) {
                write_row<Format>(problem, begin + r, state.gains[r],
                                  state.choices.data() + r * blocks);
            }
        });
}

} // namespace

// `format` is 0 for IQ1_M, 1 for IQ2_XXS and 2 for IQ2_XS. Returns 0, or 1
// when a thread or memory could not be allocated. The caller validates shapes, finiteness, the
// factor's positive diagonal and the grid's alignment.
extern "C" int ninfer_iq_encode(int format, const float* grid, const float* rows,
                                const float* importance, const float* factor,
                                std::int64_t row_count, std::int64_t columns, int threads,
                                std::uint8_t* out) {
    const Problem problem{grid, rows, importance, factor, row_count, columns, out};
    try {
        switch (format) {
        case 0:
            encode_rows<Iq1M>(problem, threads);
            break;
        case 1:
            encode_rows<Iq2Xxs>(problem, threads);
            break;
        default:
            encode_rows<Iq2Xs>(problem, threads);
            break;
        }
    } catch (const std::bad_alloc&) { return 1; } catch (const std::system_error&) {
        return 1;
    }
    return 0;
}
