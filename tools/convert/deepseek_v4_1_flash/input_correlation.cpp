// Second moments of the routed experts' inputs and their triangular factors, for `iq_encoder.cpp`.
// `iq_encode.py` compiles this file.
//
// A BLAS would be faster, but its results depend on its build and thread count, and the encoded
// bytes with them. These loops only use correctly rounded IEEE operations in a fixed order (plus
// the C library's exp in the activation), so they must be compiled with -ffp-contract=off.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

namespace {

using Vec                          = float __attribute__((vector_size(64)));
using WideVec                      = double __attribute__((vector_size(64)));
constexpr std::int64_t kLanes      = 16;
constexpr std::int64_t kWideLanes  = 8;
constexpr std::int64_t kRowBlock   = 64;    // Input rows summed in FP32 before the FP64 total.
constexpr std::int64_t kPivotBlock = 64;    // Columns factored together.
constexpr std::int64_t kInnerBlock = 512;   // Columns per pass of the update, to stay in L2.
constexpr float kActivationLimit   = 10.0F; // `SWIGLU_LIMIT` of the reference forward.

template <class V, class T>
V load(const T* source) {
    V value;
    std::memcpy(&value, source, sizeof(value));
    return value;
}

template <class V>
auto sum(const V& value) {
    constexpr int kCount = sizeof(V) / sizeof(value[0]);
    auto total           = value[0];
    for (int i = 1; i < kCount; ++i) total += value[i];
    return total;
}

// FP32 values of BF16 words.
void widen(const std::uint16_t* words, std::int64_t count, float* values) {
    for (std::int64_t i = 0; i < count; ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(words[i]) << 16;
        std::memcpy(values + i, &bits, sizeof(bits));
    }
}

// Scale each row by the square root of its weight, so that its square enters with the weight.
void weigh(float* rows, const float* weight, std::int64_t count, std::int64_t columns) {
    for (std::int64_t r = 0; r < count; ++r) {
        const float scale = std::sqrt(weight[r]);
        for (std::int64_t k = 0; k < columns; ++k) rows[r * columns + k] *= scale;
    }
}

// moment += rows^T rows on and below the diagonal, for `count` <= kRowBlock rows of `columns`.
void accumulate(const float* rows, std::int64_t count, std::int64_t columns, double* moment) {
    constexpr std::int64_t kTile = 4; // Output rows computed together.
    std::array<Vec, kRowBlock> packed;
    for (std::int64_t j = 0; j < columns; j += kLanes) {
        for (std::int64_t r = 0; r < count; ++r) packed[r] = load<Vec>(rows + r * columns + j);
        for (std::int64_t i = j; i < columns; i += kTile) {
            std::array<Vec, kTile> total{};
            for (std::int64_t r = 0; r < count; ++r) {
                for (std::int64_t t = 0; t < kTile; ++t) {
                    total[t] += rows[r * columns + i + t] * packed[r];
                }
            }
            for (std::int64_t t = 0; t < kTile; ++t) {
                const std::int64_t width = std::min(kLanes, i + t + 1 - j);
                double* out              = moment + (i + t) * columns + j;
                for (std::int64_t k = 0; k < width; ++k) out[k] += total[t][k];
            }
        }
    }
}

// out[r][m] = x[r] . matrix[m] for `count` rows x of `columns` values.
void project(const float* x, std::int64_t count, const float* matrix, std::int64_t outputs,
             std::int64_t columns, float* out) {
    for (std::int64_t m = 0; m < outputs; ++m) {
        for (std::int64_t r = 0; r < count; ++r) {
            std::array<Vec, 4> total{};
            for (std::int64_t k = 0; k < columns; k += 4 * kLanes) {
                for (std::int64_t v = 0; v < 4; ++v) {
                    total[v] += load<Vec>(x + r * columns + k + v * kLanes) *
                                load<Vec>(matrix + m * columns + k + v * kLanes);
                }
            }
            out[r * outputs + m] = sum((total[0] + total[1]) + (total[2] + total[3]));
        }
    }
}

// a[i][j] -= sum over k < pivot of a[i][k] a[j][k] for i >= pivot and pivot <= j < pivot + width.
void update(double* a, std::int64_t columns, std::int64_t pivot, std::int64_t width) {
    for (std::int64_t begin = 0; begin < pivot; begin += kInnerBlock) {
        const std::int64_t end = std::min(begin + kInnerBlock, pivot);
        for (std::int64_t i = pivot; i < columns; ++i) {
            for (std::int64_t j = pivot; j < std::min(pivot + width, i + 1); ++j) {
                std::array<WideVec, 4> total{};
                for (std::int64_t k = begin; k < end; k += 4 * kWideLanes) {
                    for (std::int64_t v = 0; v < 4; ++v) {
                        total[v] += load<WideVec>(a + i * columns + k + v * kWideLanes) *
                                    load<WideVec>(a + j * columns + k + v * kWideLanes);
                    }
                }
                a[i * columns + j] -= sum((total[0] + total[1]) + (total[2] + total[3]));
            }
        }
    }
}

// Cholesky factor of the lower triangle of `a`, in place. False if a pivot is not positive.
bool factorize(double* a, std::int64_t columns) {
    static_assert(kPivotBlock % (4 * kWideLanes) == 0 && kInnerBlock % (4 * kWideLanes) == 0);
    for (std::int64_t pivot = 0; pivot < columns; pivot += kPivotBlock) {
        const std::int64_t width = std::min(kPivotBlock, columns - pivot);
        update(a, columns, pivot, width);
        for (std::int64_t i = pivot; i < columns; ++i) {
            for (std::int64_t j = pivot; j < std::min(pivot + width, i + 1); ++j) {
                double value = a[i * columns + j];
                for (std::int64_t k = pivot; k < j; ++k) {
                    value -= a[i * columns + k] * a[j * columns + k];
                }
                if (i == j) {
                    if (!(value > 0)) return false;
                    a[i * columns + i] = std::sqrt(value);
                } else {
                    a[i * columns + j] = value / a[j * columns + j];
                }
            }
        }
    }
    return true;
}

} // namespace

// Add weight * x^T x of `count` BF16 rows to the lower triangle of `moment` [columns][columns].
// `columns` is a multiple of 16. Returns 0, or 1 without memory.
extern "C" int ninfer_input_moment(const std::uint16_t* x, const float* row_weight,
                                   std::int64_t count, std::int64_t columns, double* moment) {
    try {
        std::vector<float> rows(static_cast<std::size_t>(kRowBlock * columns));
        for (std::int64_t begin = 0; begin < count; begin += kRowBlock) {
            const std::int64_t size = std::min(kRowBlock, count - begin);
            widen(x + begin * columns, size * columns, rows.data());
            weigh(rows.data(), row_weight + begin, size, columns);
            accumulate(rows.data(), size, columns, moment);
        }
    } catch (const std::bad_alloc&) { return 1; }
    return 0;
}

// Add weight * h^T h to the lower triangle of `moment` [outputs][outputs] for the down-projection
// inputs h = swiglu(gate x, up x) of `count` BF16 rows x. `outputs` is a multiple of 16 and
// `columns` of
// 64. Returns 0, or 1 without memory.
extern "C" int ninfer_down_moment(const std::uint16_t* x, const float* row_weight,
                                  std::int64_t count, const float* gate, const float* up,
                                  std::int64_t outputs, std::int64_t columns, double* moment) {
    try {
        const auto size = static_cast<std::size_t>(kRowBlock * outputs);
        std::vector<float> wide(static_cast<std::size_t>(kRowBlock * columns));
        std::vector<float> g(size);
        std::vector<float> u(size);
        for (std::int64_t begin = 0; begin < count; begin += kRowBlock) {
            const std::int64_t rows = std::min(kRowBlock, count - begin);
            widen(x + begin * columns, rows * columns, wide.data());
            project(wide.data(), rows, gate, outputs, columns, g.data());
            project(wide.data(), rows, up, outputs, columns, u.data());
            for (std::int64_t i = 0; i < rows * outputs; ++i) {
                const float value = std::min(g[i], kActivationLimit);
                g[i]              = value / (1 + std::exp(-value)) *
                                    std::clamp(u[i], -kActivationLimit, kActivationLimit);
            }
            weigh(g.data(), row_weight + begin, rows, outputs);
            accumulate(g.data(), rows, outputs, moment);
        }
    } catch (const std::bad_alloc&) { return 1; }
    return 0;
}

// Scale the lower triangle of `moment` to a correlation R, damp it to (1 - damping) R + damping I
// and write its L (unit lower triangular) with D on the diagonal, R = L D L^T, to `factor`; the
// upper triangle of `factor` is zero. `moment` is overwritten. `columns` is a multiple of 64.
// Returns 0, or 2 when a diagonal element or pivot is not positive and finite.
extern "C" int ninfer_correlation_factor(double* moment, std::int64_t columns, double damping,
                                         float* factor) {
    for (std::int64_t i = 0; i < columns; ++i) {
        const double diagonal = moment[i * columns + i];
        if (!(diagonal > 0) || !std::isfinite(diagonal)) return 2;
        moment[i * columns + i] = 1 / std::sqrt(diagonal);
    }
    for (std::int64_t i = 0; i < columns; ++i) {
        const double row = (1 - damping) * moment[i * columns + i];
        for (std::int64_t j = 0; j < i; ++j) {
            moment[i * columns + j] *= row * moment[j * columns + j];
        }
    }
    for (std::int64_t i = 0; i < columns; ++i) moment[i * columns + i] = 1;
    if (!factorize(moment, columns)) return 2;
    for (std::int64_t i = 0; i < columns; ++i) {
        for (std::int64_t j = 0; j < columns; ++j) {
            const double pivot      = moment[j * columns + j];
            const double value      = j < i    ? moment[i * columns + j] / pivot
                                      : j == i ? pivot * pivot
                                               : 0;
            factor[i * columns + j] = static_cast<float>(value);
        }
    }
    return 0;
}
