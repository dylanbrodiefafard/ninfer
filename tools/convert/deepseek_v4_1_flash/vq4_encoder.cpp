// Encoder from FP32 rows to `VQ4B6_BOOK32` or `VQ4B7_BOOK16` row segments
// (docs/maintainer/tensor-formats.md Sections 3.9 and 3.10). `vq4_encode.py` compiles this file
// once per format, with NINFER_VQ4_CODE_BITS 6 or 7, and calls `ninfer_vq4_encode`.
//
// For a row x and its encoding x' the encoder minimizes sum(w (x' - x)^2), w the importance of each
// column. A segment of 256 weights starts from the scale f = unit * rms, the weighted RMS of its
// source. For a sub-block with book b (its twin bit included) and level m, a group of four weights
// and the scale s = f m, the error of the code with values v is
//
//     sum(w x^2) - 2 s A + s^2 B,   A = sum(w x v),   B = sum(w v^2),
//
// so one table of A per book serves all gains, and the search visits every code of every book at
// every gain. The descriptor with the least error wins, the lowest on a tie.
//
// The chosen codes are shorter than their source by the energy they miss, and the losses of gate,
// up and down would multiply in the expert's output. Each row's scales are therefore stretched so
// that sum(w x x') = sum(w x^2). A stored base has only eight steps per octave: the rounding errors
// are carried from segment to segment so that they cancel in that sum.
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

using Vec = float __attribute__((vector_size(64)));
// One value per code and book: [code][book / 16] with a book per lane.
using Table = std::array<std::array<Vec, kBookVectors>, kCodes>;

float at(const Table& table, int code, int book) {
    return table[code][book / kLanes][book % kLanes];
}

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

float row_scale(int base) {
    return std::ldexp(1.0F + static_cast<float>(base % 8) / 8, base / 8 - 32);
}

struct Problem {
    const std::int8_t* books; // [kStoredBooks][kCodes / 2][4]
    const float* rows;        // [row_count][columns]
    const float* importance;  // [columns]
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
                }
            }
        }
    }

    std::array<Table, kGroupWeights> values;
};

// The descriptors, codes and scale of one segment before its base is rounded.
struct Segment {
    std::array<std::uint8_t, kSubBlocks> descriptor{};
    std::array<std::uint8_t, kGroups> code{};
    float scale    = 0;
    double overlap = 0; // sum(w x x') at `scale`.
};

class Encoder {
public:
    explicit Encoder(const Problem& problem, const Codebook& codebook)
        : problem_(problem), codebook_(codebook),
          weight_(static_cast<std::size_t>(problem.columns)),
          energy_(static_cast<std::size_t>(problem.columns / kGroupWeights)) {
        double sum = 0;
        for (std::int64_t k = 0; k < problem.columns; ++k) sum += problem.importance[k];
        // Columns without importance still need defined codes; far below the mean they do not
        // matter.
        const double mean = sum / static_cast<double>(problem.columns);
        for (std::int64_t k = 0; k < problem.columns; ++k) {
            weight_[k] =
                sum > 0 ? static_cast<float>(std::max(problem.importance[k] / mean, 1e-9)) : 1.0F;
        }
        for (std::int64_t g = 0; g < problem.columns / kGroupWeights; ++g) {
            Table& energy = energy_[g];
            energy        = {};
            for (int j = 0; j < kGroupWeights; ++j) {
                const float w = weight_[g * kGroupWeights + j];
                for (int code = 0; code < kCodes; ++code) {
                    for (int v = 0; v < kBookVectors; ++v) {
                        const Vec value = codebook.values[j][code][v];
                        energy[code][v] += w * value * value;
                    }
                }
            }
        }
    }

    // Encodes rows [begin, end), at most kRowsPerTask. Returns false when a scale has no base byte.
    bool encode_rows(std::int64_t begin, std::int64_t end, std::vector<Segment>& segments) const {
        const std::int64_t count = problem_.columns / kSegmentWeights;
        std::array<double, kRowsPerTask> source{};
        for (std::int64_t s = 0; s < count; ++s) {
            for (std::int64_t row = begin; row < end; ++row) {
                source[row - begin] += encode_segment(problem_.rows + row * problem_.columns, s,
                                                      segments[(row - begin) * count + s]);
            }
        }
        for (std::int64_t row = begin; row < end; ++row) {
            const std::span<const Segment> own(segments.data() + (row - begin) * count,
                                               static_cast<std::size_t>(count));
            if (!store_row(own, source[row - begin], problem_.out + row * count * kSegmentBytes)) {
                return false;
            }
        }
        return true;
    }

private:
    // Chooses the bases of a row's segments and packs them; `source` is the row's sum(w x^2).
    static bool store_row(std::span<const Segment> segments, double source, std::uint8_t* out) {
        double overlap = 0;
        for (const Segment& segment : segments) overlap += segment.overlap;
        const double stretch = overlap > 0 ? source / overlap : 1;
        double missing       = 0; // What the segments so far fall short of in sum(w x x').
        for (const Segment& segment : segments) {
            const double target = segment.scale * stretch;
            int base            = 0;
            if (target > 0) {
                const double wanted =
                    segment.overlap > 0
                        ? target + std::clamp(missing / segment.overlap * segment.scale,
                                              -target / 16, target / 16)
                        : target;
                base = nearest_base(wanted);
                if (base == kBases) return false;
                missing += segment.overlap * (stretch - row_scale(base) / segment.scale);
            }
            pack(segment, base, out);
            out += kSegmentBytes;
        }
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

    // Fills `segment` and returns sum(w x^2).
    double encode_segment(const float* row, std::int64_t index, Segment& segment) const {
        const float* x = row + index * kSegmentWeights;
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
        // Errors are compared in units of the scale, which keeps them far from the FP32 limits.
        std::array<float, kSegmentWeights> wx; // 2 w x
        for (int k = 0; k < kSegmentWeights; ++k) wx[k] = 2.0F * w[k] * (x[k] / segment.scale);
        for (int ib = 0; ib < kSubBlocks; ++ib) {
            const int first = ib * kSubBlockGroups;
            const int choice =
                search_descriptor(index * kGroups + first, wx.data() + first * kGroupWeights);
            const int book         = choice % kBooks;
            const auto level       = static_cast<float>(kMinLevel + choice / kBooks);
            segment.descriptor[ib] = static_cast<std::uint8_t>(choice);
            for (int group = first; group < first + kSubBlockGroups; ++group) {
                const float* target =
                    wx.data() + static_cast<std::ptrdiff_t>(group) * kGroupWeights;
                const Table& square = energy_[index * kGroups + group];
                float least         = kInfinity;
                int chosen          = 0;
                for (int code = 0; code < kCodes; ++code) {
                    const float error =
                        std::fma(level, at(square, code, book), -overlap(target, code, book));
                    if (error < least) {
                        least  = error;
                        chosen = code;
                    }
                }
                segment.code[group] = static_cast<std::uint8_t>(chosen);
                segment.overlap += 0.5 * static_cast<double>(overlap(target, chosen, book)) *
                                   level * segment.scale * segment.scale;
            }
        }
        return energy;
    }

    // 2 A of one code from its group's 2 w x, with the roundings of `search_descriptor`.
    float overlap(const float* wx, int code, int book) const {
        float sum = 0;
        for (int j = 0; j < kGroupWeights; ++j) {
            sum = std::fma(wx[j], at(codebook_.values[j], code, book), sum);
        }
        return sum;
    }

    // The descriptor of the sub-block whose groups start at `first` in the matrix; `wx` holds 2 w
    // x. A group's error less sum(w x^2) is s (s B - 2 A), so its least code at a gain is that of
    // s B - 2 A, and the product with s follows after the minimum.
    int search_descriptor(std::int64_t first, const float* wx) const {
        std::array<std::array<Vec, kBookVectors>, kGains> cost{};
        Table overlaps;
        for (int m = 0; m < kSubBlockGroups; ++m) {
            const Table& square = energy_[first + m];
            std::array<Vec, kGroupWeights> target{};
            for (int j = 0; j < kGroupWeights; ++j) target[j] += wx[m * kGroupWeights + j];
            for (int code = 0; code < kCodes; ++code) {
                for (int v = 0; v < kBookVectors; ++v) {
                    Vec sum{};
                    for (int j = 0; j < kGroupWeights; ++j) {
                        sum = multiply_add(target[j], codebook_.values[j][code][v], sum);
                    }
                    overlaps[code][v] = sum;
                }
            }
            std::array<Vec, kGains> level{};
            for (int gain = 0; gain < kGains; ++gain) {
                level[gain] += static_cast<float>(kMinLevel + gain);
            }
            for (int v = 0; v < kBookVectors; ++v) {
                std::array<Vec, kGains> lowest{};
                for (Vec& lanes : lowest) lanes += kInfinity;
                for (int code = 0; code < kCodes; ++code) {
                    for (int gain = 0; gain < kGains; ++gain) {
                        const Vec error =
                            multiply_subtract(level[gain], square[code][v], overlaps[code][v]);
                        lowest[gain] = lower(error, lowest[gain]);
                    }
                }
                for (int gain = 0; gain < kGains; ++gain) {
                    cost[gain][v] += level[gain] * lowest[gain];
                }
            }
        }
        int descriptor = 0;
        float best     = kInfinity;
        for (int d = 0; d < kGains * kBooks; ++d) {
            const float error = cost[d / kBooks][d % kBooks / kLanes][d % kLanes];
            if (error < best) {
                best       = error;
                descriptor = d;
            }
        }
        return descriptor;
    }

    static void pack(const Segment& segment, int base, std::uint8_t* out) {
        out[0] = static_cast<std::uint8_t>(base);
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
    std::vector<float> weight_;
    std::vector<Table> energy_; // B of every group of columns.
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
                                 const float* importance, std::int64_t row_count,
                                 std::int64_t columns, int threads, std::uint8_t* out) {
    try {
        return encode({books, rows, importance, row_count, columns, unit, out}, threads) ? 0 : 2;
    } catch (const std::bad_alloc&) { return 1; } catch (const std::system_error&) {
        return 1;
    }
}
