// Encoder from FP32 rows to `VQ4B6_BOOK32` or `VQ4B7_BOOK16` row segments
// (docs/maintainer/tensor-formats.md Sections 3.9 and 3.10). `vq4_encode.py` compiles this file
// once per format, with NINFER_VQ4_CODE_BITS 6 or 7, and calls `ninfer_vq4_encode`.
//
// For a row x and its encoding x' the encoder minimizes sum(w (x' - x)^2), w the importance of each
// column. A segment of 256 weights starts from the scale f = unit * rms, the weighted RMS of its
// source. For a sub-block with book b (its twin bit included) and level m, a group of four weights
// and the scale s = f m, the error of the code with values v is
//
//     sum(w x^2) + s (s B - 2 A),   A = sum(w x v),   B = sum(w v^2).
//
// The descriptor with the least error over all books, gains and codes wins, the lowest on a tie.
// Not every gain needs a look: the least s B - 2 A over the codes is concave in s, so its values at
// the two outer gains bound the inner ones from below by the chord between them. Only a book whose
// bound is below the best error so far is evaluated there.
//
// The chosen codes are shorter than their source by the energy they miss, and the losses of gate,
// up and down would multiply in the expert's output. Each row's scales are therefore stretched so
// that sum(w x x') = sum(w x^2). A stored base has only eight steps per octave: the rounding errors
// are carried from segment to segment so that they cancel in that sum.
//
// Error feedback, for a caller that knows how the inputs correlate. With e = s (x' - x), s the
// square root of the importance over its mean and R = L D L^T the correlation of the inputs, the
// error of the output is
//
//     e^T R e = sum over j of D_j (e_j + sum over k > j of L_kj e_k)^2.
//
// The segments of a row are then encoded from the last to the first. For the columns j of a segment
// the later segments fix P_j = sum(L_kj e_k), and with L' the segment's own block of L and
// L'^T t = P the segment's error is |D^(1/2) L'^T (e + t)|^2. Its search keeps the diagonal of that
// form: the target is x - t / s and the weight of column k is s_k^2 (D_k + sum of L_kj^2 D_j over
// the segment's columns j < k). A segment gets its base at once, with a stretch of its own to
// sum(w x x') = sum(w x^2) for the original x and the importance alone, so that the error fed back
// is that of the stored values.
//
// The result does not depend on the thread count or the instruction set: threads share no
// floating-point state, only correctly rounded IEEE operations are used, and the file must be
// compiled with -ffp-contract=off.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef __AVX512F__
#    include <immintrin.h>
#endif

namespace {

constexpr int kSegmentWeights = 256;
constexpr int kSubBlocks      = 8;
constexpr int kSubBlockGroups = 8;
constexpr int kCodeBits       = NINFER_VQ4_CODE_BITS;
static_assert(kCodeBits == 6 || kCodeBits == 7);
constexpr int kSegmentBytes         = 1 + kSubBlocks + kSubBlocks * kCodeBits;
constexpr int kGroups               = kSubBlocks * kSubBlockGroups;
constexpr int kGroupWeights         = 4;
constexpr int kCodes                = 1 << kCodeBits;
constexpr int kStoredBooks          = 2048 / kCodes;
constexpr int kBooks                = 64; // The stored ones, then their twins by the twin bits.
constexpr int kGains                = 256 / kBooks;
constexpr int kMinLevel             = 5;
constexpr int kLanes                = 16;
constexpr int kBookVectors          = kBooks / kLanes;
constexpr int kBases                = 256;
constexpr std::int64_t kRowsPerTask = 64; // They share a segment's tables in the cache.
constexpr float kInfinity           = std::numeric_limits<float>::infinity();
// Relative to a sub-block's energy; far above the rounding errors of the sums compared.
constexpr float kBoundSlack = 1e-4F;
// Bounds of the stretch of one segment, with error feedback.
constexpr double kLeastStretch = 0.5;
constexpr double kMostStretch  = 2;

using Vec = float __attribute__((vector_size(64)));
// One value per code and book: [code][book / 16] with a book per lane.
using Table = std::array<std::array<Vec, kBookVectors>, kCodes>;

constexpr int kCodeVectors = kCodes / kLanes;
constexpr Vec kOnes        = Vec{} + 1.0F;
// One value per book and code: [book][code / 16] with a code per lane.
using BookTable = std::array<std::array<Vec, kCodeVectors>, kBooks>;

// x y - z and x y + z with one rounding, and the lower of x and y.
#ifdef __AVX512F__
Vec multiply_subtract(Vec x, Vec y, Vec z) {
    return reinterpret_cast<Vec>(_mm512_fmsub_ps(x, y, z));
}

Vec multiply_add(Vec x, Vec y, Vec z) { return reinterpret_cast<Vec>(_mm512_fmadd_ps(x, y, z)); }

Vec lower(Vec x, Vec y) { return reinterpret_cast<Vec>(_mm512_min_ps(x, y)); }
#else
Vec multiply_subtract(Vec x, Vec y, Vec z) {
    for (int i = 0; i < kLanes; ++i) x[i] = std::fma(x[i], y[i], -z[i]);
    return x;
}

Vec multiply_add(Vec x, Vec y, Vec z) {
    for (int i = 0; i < kLanes; ++i) x[i] = std::fma(x[i], y[i], z[i]);
    return x;
}

Vec lower(Vec x, Vec y) { return x < y ? x : y; }
#endif

// y += a x, each element with one rounding.
void add_scaled(float* y, const float* x, float a, std::int64_t count) {
    for (std::int64_t i = 0; i < count; ++i) y[i] = std::fma(a, x[i], y[i]);
}

float row_scale(int base) {
    return std::ldexp(1.0F + static_cast<float>(base % 8) / 8, base / 8 - 32);
}

struct Problem {
    const std::int8_t* books; // [kStoredBooks][kCodes / 2][4]
    const float* rows;        // [row_count][columns]
    const float* importance;  // [columns]
    // [columns][columns], L below the diagonal and D on it, or null without error feedback.
    const float* factor;
    std::int64_t row_count;
    std::int64_t columns;
    float unit;
    std::uint8_t* out; // [row_count][columns / 256][kSegmentBytes]
};

struct Codebook {
    explicit Codebook(const std::int8_t* books) {
        for (int book = 0; book < kBooks; ++book) {
            const int twin = book / kStoredBooks; // Bit 0: weights 2 and 3, bit 1: 1 and 3.
            for (int code = 0; code < kCodes; ++code) {
                const std::int8_t* entry =
                    books +
                    (book % kStoredBooks * (kCodes / 2) + code % (kCodes / 2)) * kGroupWeights;
                for (int j = 0; j < kGroupWeights; ++j) {
                    const bool complement =
                        ((code >= kCodes / 2) + (twin & 1) * (j / 2) + (twin >> 1) * (j % 2)) % 2 !=
                        0;
                    const int value = complement ? -1 - entry[j] : entry[j];
                    values[j][code][book / kLanes][book % kLanes] = static_cast<float>(value);
                    codes[j][book][code / kLanes][code % kLanes]  = static_cast<float>(value);
                    squares[j][book][code / kLanes][code % kLanes] =
                        static_cast<float>(value * value);
                }
            }
        }
    }

    std::array<Table, kGroupWeights> values;
    std::array<BookTable, kGroupWeights> codes; // The same values.
    std::array<BookTable, kGroupWeights> squares;
};

// One encoded segment. The base is the rounded product of `scale` and a stretch.
struct Segment {
    std::array<std::uint8_t, kSubBlocks> descriptor{};
    std::array<std::uint8_t, kGroups> code{};
    float scale    = 0;
    double overlap = 0; // sum(w x x') at `scale`.
    int base       = 0;
};

class Encoder {
public:
    explicit Encoder(const Problem& problem, const Codebook& codebook)
        : problem_(problem), codebook_(codebook),
          importance_(static_cast<std::size_t>(problem.columns)),
          energy_(static_cast<std::size_t>(problem.columns / kGroupWeights)) {
        double sum = 0;
        for (std::int64_t k = 0; k < problem.columns; ++k) sum += problem.importance[k];
        // Columns without importance still need defined codes; far below the mean they do not
        // matter.
        const double mean = sum / static_cast<double>(problem.columns);
        for (std::int64_t k = 0; k < problem.columns; ++k) {
            importance_[k] =
                sum > 0 ? static_cast<float>(std::max(problem.importance[k] / mean, 1e-9)) : 1.0F;
        }
        weight_ = importance_;
        if (problem.factor != nullptr) {
            root_.resize(importance_.size());
            for (std::int64_t k = 0; k < problem.columns; ++k) {
                root_[k]         = std::sqrt(importance_[k]);
                const float* row = problem.factor + k * problem.columns;
                double total     = row[k];
                for (std::int64_t j = k - k % kSegmentWeights; j < k; ++j) {
                    const double diagonal = problem.factor[j * problem.columns + j];
                    total += static_cast<double>(row[j]) * row[j] * diagonal;
                }
                weight_[k] = static_cast<float>(importance_[k] * total);
            }
        }
        for (std::int64_t g = 0; g < problem.columns / kGroupWeights; ++g) {
            Table& energy = energy_[g];
            energy        = {};
            for (int j = 0; j < kGroupWeights; ++j) {
                const float w = weight_[g * kGroupWeights + j];
                for (int code = 0; code < kCodes; ++code) {
                    for (int v = 0; v < kBookVectors; ++v) {
                        const Vec value = codebook.values[j][code][v];
                        energy[code][v] = multiply_add(w * kOnes, value * value, energy[code][v]);
                    }
                }
            }
        }
    }

    // Encodes rows [begin, end), at most kRowsPerTask. Returns false when a scale has no base byte.
    bool encode_rows(std::int64_t begin, std::int64_t end, std::vector<Segment>& segments) const {
        const std::int64_t count = problem_.columns / kSegmentWeights;
        std::array<double, kRowsPerTask> source{};
        std::vector<Targets> targets(static_cast<std::size_t>(end - begin));
        Feedback feedback;
        if (problem_.factor != nullptr) {
            feedback.pull.resize(static_cast<std::size_t>((end - begin) * problem_.columns));
            feedback.error.resize(static_cast<std::size_t>(end - begin));
            feedback.missing.resize(static_cast<std::size_t>(end - begin));
        }
        for (std::int64_t step = 0; step < count; ++step) {
            const std::int64_t s = problem_.factor != nullptr ? count - 1 - step : step;
            const auto segment   = [&](std::int64_t row) -> Segment& {
                return segments[(row - begin) * count + s];
            };
            for (std::int64_t row = begin; row < end; ++row) {
                const float* x = problem_.rows + row * problem_.columns + s * kSegmentWeights;
                std::array<float, kSegmentWeights> shifted;
                if (problem_.factor != nullptr) {
                    shift_target(x, feedback.pull.data() + (row - begin) * problem_.columns, s,
                                 shifted);
                    x = shifted.data();
                }
                source[row - begin] += scale_segment(x, s, segment(row), targets[row - begin]);
            }
            // The rows share the tables of a sub-block, which stay in the cache.
            for (int ib = 0; ib < kSubBlocks; ++ib) {
                for (std::int64_t row = begin; row < end; ++row) {
                    if (segment(row).scale > 0) {
                        encode_sub_block(s, ib, targets[row - begin], segment(row));
                    }
                }
            }
            if (problem_.factor == nullptr) continue;
            for (std::int64_t row = begin; row < end; ++row) {
                if (!finish_segment(problem_.rows + row * problem_.columns + s * kSegmentWeights, s,
                                    segment(row), feedback.missing[row - begin],
                                    feedback.error[row - begin])) {
                    return false;
                }
            }
            feed_back(s, feedback);
        }
        for (std::int64_t row = begin; row < end; ++row) {
            const std::span<Segment> own(segments.data() + (row - begin) * count,
                                         static_cast<std::size_t>(count));
            if (problem_.factor == nullptr && !choose_bases(own, source[row - begin])) return false;
            std::uint8_t* out = problem_.out + row * count * kSegmentBytes;
            for (const Segment& segment : own) {
                pack(segment, out);
                out += kSegmentBytes;
            }
        }
        return true;
    }

private:
    // 2 w x of a segment, x in units of its scale, which keeps the errors far from the FP32 limits.
    using Targets = std::array<float, kSegmentWeights>;

    // Per row of a task: P, [rows][columns]; e of its last segment; and `missing` of choose_base.
    struct Feedback {
        std::vector<float> pull;
        std::vector<std::array<float, kSegmentWeights>> error;
        std::vector<double> missing;
    };

    // The search target x - t / s of a row's segment `index`; `pull` is the row's P.
    void shift_target(const float* x, const float* pull, std::int64_t index,
                      std::array<float, kSegmentWeights>& target) const {
        const std::int64_t first = index * kSegmentWeights;
        std::array<float, kSegmentWeights> t;
        std::copy_n(pull + first, kSegmentWeights, t.begin());
        for (int k = kSegmentWeights - 1; k > 0; --k) {
            add_scaled(t.data(), problem_.factor + (first + k) * problem_.columns + first, -t[k],
                       k);
        }
        for (int k = 0; k < kSegmentWeights; ++k) target[k] = x[k] - t[k] / root_[first + k];
    }

    // Chooses the base of an encoded segment with the original source `x` and sets e. Returns false
    // when its scale has no base byte.
    bool finish_segment(const float* x, std::int64_t index, Segment& segment, double& missing,
                        std::array<float, kSegmentWeights>& error) const {
        const float* w = importance_.data() + index * kSegmentWeights;
        std::array<float, kSegmentWeights> value{};
        if (segment.scale > 0) {
            for (int g = 0; g < kGroups; ++g) {
                const int descriptor = segment.descriptor[g / kSubBlockGroups];
                const int code       = segment.code[g];
                const float scale =
                    segment.scale * static_cast<float>(kMinLevel + descriptor / kBooks);
                for (int j = 0; j < kGroupWeights; ++j) {
                    value[g * kGroupWeights + j] =
                        scale *
                        codebook_.codes[j][descriptor % kBooks][code / kLanes][code % kLanes];
                }
            }
        }
        double energy   = 0;
        segment.overlap = 0;
        for (int k = 0; k < kSegmentWeights; ++k) {
            const double weighted = static_cast<double>(w[k]) * x[k];
            energy += weighted * x[k];
            segment.overlap += weighted * value[k];
        }
        const double stretch =
            segment.overlap > 0 ? std::clamp(energy / segment.overlap, kLeastStretch, kMostStretch)
                                : 1;
        if (!choose_base(segment, stretch, missing)) return false;
        const float stored = segment.scale > 0 ? row_scale(segment.base) / segment.scale : 0.0F;
        const float* root  = root_.data() + index * kSegmentWeights;
        for (int k = 0; k < kSegmentWeights; ++k) {
            error[k] = root[k] * std::fma(stored, value[k], -x[k]);
        }
        return true;
    }

    // Adds the errors of every row's segment `index` to P of the columns before it.
    void feed_back(std::int64_t index, Feedback& feedback) const {
        constexpr std::int64_t kBlock = 512; // Columns per pass, whose part of L stays in L2.
        const std::int64_t first      = index * kSegmentWeights;
        for (std::int64_t begin = 0; begin < first; begin += kBlock) {
            const std::int64_t width = std::min(kBlock, first - begin);
            for (std::size_t row = 0; row < feedback.error.size(); ++row) {
                float* pull = feedback.pull.data() + row * problem_.columns + begin;
                for (int k = 0; k < kSegmentWeights; ++k) {
                    add_scaled(pull, problem_.factor + (first + k) * problem_.columns + begin,
                               feedback.error[row][k], width);
                }
            }
        }
    }

    // Chooses the bases of a row's segments; `source` is the row's sum(w x^2). Returns false when a
    // scale has no base byte.
    static bool choose_bases(std::span<Segment> segments, double source) {
        double overlap = 0;
        for (const Segment& segment : segments) overlap += segment.overlap;
        const double stretch = overlap > 0 ? source / overlap : 1;
        double missing       = 0;
        for (Segment& segment : segments) {
            if (!choose_base(segment, stretch, missing)) return false;
        }
        return true;
    }

    // Sets the base for `stretch` times the segment's scale. `missing` is what the row's segments
    // so far fall short of in sum(w x x'), which this one makes up for within limits.
    static bool choose_base(Segment& segment, double stretch, double& missing) {
        const double target = segment.scale * stretch;
        if (!(target > 0)) return true;
        const double wanted = segment.overlap > 0
                                  ? target + std::clamp(missing / segment.overlap * segment.scale,
                                                        -target / 16, target / 16)
                                  : target;
        segment.base        = nearest_base(wanted);
        if (segment.base == kBases) return false;
        missing += segment.overlap * (stretch - row_scale(segment.base) / segment.scale);
        return true;
    }

    // The base with the nearest scale, the lower on a tie, or kBases above the largest scale.
    static int nearest_base(double scale) {
        if (!(scale <= row_scale(kBases - 1))) return kBases;
        int base = 0;
        while (base + 1 < kBases &&
               std::fabs(row_scale(base + 1) - scale) < std::fabs(row_scale(base) - scale)) {
            ++base;
        }
        return base;
    }

    // Sets the scale and the targets of a segment with source `x` and returns sum(w x^2).
    double scale_segment(const float* x, std::int64_t index, Segment& segment,
                         Targets& targets) const {
        const float* w = weight_.data() + index * kSegmentWeights;
        double energy  = 0;
        double weight  = 0;
        for (int k = 0; k < kSegmentWeights; ++k) {
            energy += static_cast<double>(w[k]) * x[k] * x[k];
            weight += w[k];
        }
        segment       = {};
        segment.scale = static_cast<float>(std::sqrt(energy / weight)) * problem_.unit;
        if (!(segment.scale > 0)) return 0;
        for (int k = 0; k < kSegmentWeights; ++k) targets[k] = 2.0F * w[k] * (x[k] / segment.scale);
        return energy;
    }

    void encode_sub_block(std::int64_t index, int ib, const Targets& targets,
                          Segment& segment) const {
        const int first        = ib * kSubBlockGroups;
        const float* wx        = targets.data() + std::ptrdiff_t{first} * kGroupWeights;
        const float* w         = weight_.data() + index * kSegmentWeights + first * kGroupWeights;
        const int choice       = search_descriptor(index * kGroups + first, wx, w);
        const int book         = choice % kBooks;
        const auto level       = static_cast<float>(kMinLevel + choice / kBooks);
        segment.descriptor[ib] = static_cast<std::uint8_t>(choice);
        for (int m = 0; m < kSubBlockGroups; ++m) {
            CodeVectors overlap;
            CodeVectors square;
            sums(wx + m * kGroupWeights, w + m * kGroupWeights, book, overlap, square);
            float least = kInfinity;
            int chosen  = 0;
            for (int code = 0; code < kCodes; ++code) {
                const float error = std::fma(level, square[code / kLanes][code % kLanes],
                                             -overlap[code / kLanes][code % kLanes]);
                if (error < least) {
                    least  = error;
                    chosen = code;
                }
            }
            segment.code[first + m] = static_cast<std::uint8_t>(chosen);
            segment.overlap += 0.5 *
                               static_cast<double>(overlap[chosen / kLanes][chosen % kLanes]) *
                               level * segment.scale * segment.scale;
        }
    }

    using CodeVectors = std::array<Vec, kCodeVectors>;

    // 2 A and B of every code of one book for a group with 2 w x in `wx`, with the roundings of the
    // tables and of `search_descriptor`.
    void sums(const float* wx, const float* w, int book, CodeVectors& overlap,
              CodeVectors& square) const {
        for (int v = 0; v < kCodeVectors; ++v) {
            Vec a{};
            Vec b{};
            for (int j = 0; j < kGroupWeights; ++j) {
                a = multiply_add(wx[j] * kOnes, codebook_.codes[j][book][v], a);
                b = multiply_add(w[j] * kOnes, codebook_.squares[j][book][v], b);
            }
            overlap[v] = a;
            square[v]  = b;
        }
    }

    // The error less sum(w x^2) of the sub-block with `book` at one of the inner levels.
    std::array<float, kGains - 2> inner_costs(const float* wx, const float* w, int book) const {
        std::array<float, kGains - 2> cost{};
        for (int m = 0; m < kSubBlockGroups; ++m) {
            CodeVectors overlap;
            CodeVectors square;
            sums(wx + m * kGroupWeights, w + m * kGroupWeights, book, overlap, square);
            for (int gain = 0; gain < kGains - 2; ++gain) {
                const auto level = static_cast<float>(kMinLevel + 1 + gain);
                Vec least        = kInfinity * kOnes;
                for (int v = 0; v < kCodeVectors; ++v) {
                    least = lower(multiply_subtract(level * kOnes, square[v], overlap[v]), least);
                }
                float lowest = least[0];
                for (int i = 1; i < kLanes; ++i) lowest = std::min(lowest, least[i]);
                cost[gain] += level * lowest;
            }
        }
        return cost;
    }

    // The descriptor of the sub-block whose groups start at `first` in the matrix; `wx` and `w`
    // hold its 2 w x and w.
    int search_descriptor(std::int64_t first, const float* wx, const float* w) const {
        constexpr auto kLow  = static_cast<float>(kMinLevel);
        constexpr auto kHigh = static_cast<float>(kMinLevel + kGains - 1);
        // Sums over the groups of the least s B - 2 A at the outer levels.
        std::array<Vec, kBookVectors> low{};
        std::array<Vec, kBookVectors> high{};
        for (int m = 0; m < kSubBlockGroups; ++m) {
            const Table& square = energy_[first + m];
            std::array<Vec, kGroupWeights> target;
            for (int j = 0; j < kGroupWeights; ++j) target[j] = wx[m * kGroupWeights + j] * kOnes;
            std::array<Vec, kBookVectors> least_low;
            std::array<Vec, kBookVectors> least_high;
            least_low.fill(kInfinity * kOnes);
            least_high.fill(kInfinity * kOnes);
            for (int code = 0; code < kCodes; ++code) {
                for (int v = 0; v < kBookVectors; ++v) {
                    Vec overlap{};
                    for (int j = 0; j < kGroupWeights; ++j) {
                        overlap = multiply_add(target[j], codebook_.values[j][code][v], overlap);
                    }
                    least_low[v]  = lower(multiply_subtract(kLow * kOnes, square[code][v], overlap),
                                          least_low[v]);
                    least_high[v] = lower(
                        multiply_subtract(kHigh * kOnes, square[code][v], overlap), least_high[v]);
                }
            }
            for (int v = 0; v < kBookVectors; ++v) {
                low[v] += least_low[v];
                high[v] += least_high[v];
            }
        }
        Choice best;
        for (int book = 0; book < kBooks; ++book) {
            best.offer(kLow * low[book / kLanes][book % kLanes], book);
            best.offer(kHigh * high[book / kLanes][book % kLanes], (kGains - 1) * kBooks + book);
        }
        float energy = 0;
        for (int k = 0; k < kSubBlockGroups * kGroupWeights; ++k) energy += wx[k] * wx[k] / w[k];
        const float slack = kBoundSlack * energy / 4;
        std::array<std::pair<float, int>, kBooks> open;
        int count = 0;
        for (int book = 0; book < kBooks; ++book) {
            const float at_low  = low[book / kLanes][book % kLanes];
            const float at_high = high[book / kLanes][book % kLanes];
            float bound         = kInfinity;
            for (int gain = 1; gain < kGains - 1; ++gain) {
                const auto part = static_cast<float>(gain) / (kGains - 1);
                bound           = std::min(bound, static_cast<float>(kMinLevel + gain) *
                                                      (at_low + part * (at_high - at_low)));
            }
            bound -= slack;
            if (bound <= best.error) open[count++] = {bound, book};
        }
        std::sort(open.begin(), open.begin() + count);
        for (int i = 0; i < count && open[i].first <= best.error; ++i) {
            const int book  = open[i].second;
            const auto cost = inner_costs(wx, w, book);
            for (int gain = 1; gain < kGains - 1; ++gain) {
                best.offer(cost[gain - 1], gain * kBooks + book);
            }
        }
        return best.descriptor;
    }

    // The least error offered and its descriptor, the lowest on a tie.
    struct Choice {
        float error    = kInfinity;
        int descriptor = 0;

        void offer(float candidate, int with) {
            if (candidate < error || (candidate == error && with < descriptor)) {
                error      = candidate;
                descriptor = with;
            }
        }
    };

    static void pack(const Segment& segment, std::uint8_t* out) {
        out[0] = static_cast<std::uint8_t>(segment.base);
        std::copy(segment.descriptor.begin(), segment.descriptor.end(), out + 1);
        for (int ib = 0; ib < kSubBlocks; ++ib) {
            std::uint64_t field = 0;
            for (int m = 0; m < kSubBlockGroups; ++m) {
                field |= static_cast<std::uint64_t>(segment.code[ib * kSubBlockGroups + m])
                         << (kCodeBits * m);
            }
            for (int i = 0; i < kCodeBits; ++i) {
                out[1 + kSubBlocks + kCodeBits * ib + i] =
                    static_cast<std::uint8_t>(field >> (8 * i));
            }
        }
    }

    const Problem& problem_;
    const Codebook& codebook_;
    std::vector<float> importance_; // Over its mean.
    std::vector<float> root_;       // s, with error feedback only.
    std::vector<float> weight_;     // w of the search.
    std::vector<Table> energy_;     // B of every group of columns.
};

// Returns false when a scale has no base byte. Throws when a thread or memory is unavailable.
bool encode(const Problem& problem, int threads) {
    const auto codebook = std::make_unique<Codebook>(problem.books);
    const Encoder encoder(problem, *codebook);
    std::atomic<std::int64_t> next{0};
    std::atomic<bool> in_range{true};
    std::atomic<bool> allocated{true};
    const auto work = [&] {
        try {
            std::vector<Segment> segments(
                static_cast<std::size_t>(kRowsPerTask * (problem.columns / kSegmentWeights)));
            for (std::int64_t begin;
                 in_range && (begin = next.fetch_add(kRowsPerTask)) < problem.row_count;) {
                const std::int64_t end = std::min(begin + kRowsPerTask, problem.row_count);
                if (!encoder.encode_rows(begin, end, segments)) in_range = false;
            }
        } catch (const std::bad_alloc&) { allocated = false; }
    };
    {
        std::vector<std::jthread> pool;
        for (int i = 1; i < threads; ++i) pool.emplace_back(work);
        work();
    }
    if (!allocated) throw std::bad_alloc();
    return in_range;
}

} // namespace

// Returns 0, 1 when a thread or memory could not be allocated, or 2 when a weight is too large for
// the format. The caller validates shapes and finiteness.
extern "C" int ninfer_vq4_encode(const std::int8_t* books, float unit, const float* rows,
                                 const float* importance, const float* factor,
                                 std::int64_t row_count, std::int64_t columns, int threads,
                                 std::uint8_t* out) {
    try {
        return encode({books, rows, importance, factor, row_count, columns, unit, out}, threads)
                   ? 0
                   : 2;
    } catch (const std::bad_alloc&) { return 1; } catch (const std::system_error&) {
        return 1;
    }
}
