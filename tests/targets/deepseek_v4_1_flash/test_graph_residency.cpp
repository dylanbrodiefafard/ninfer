#include "targets/deepseek_v4_1_flash/impl/runtime/graph_residency.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>

namespace ds = ninfer::targets::deepseek_v4_1_flash;

namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

constexpr std::size_t kMiB = std::size_t{1} << 20;

[[nodiscard]] ds::GraphShape shape(std::int32_t batch, std::int32_t width) {
    return {.batch = batch, .width = width};
}

// A device whose driver never returns executable memory: destroyed executables fund later ones.
class Device {
public:
    Device(std::size_t free_bytes, std::size_t floor_bytes)
        : free_(free_bytes), residency_(floor_bytes) {}

    // One round of `shape`, whose graphs need `bytes`. Returns whether it had to build them.
    bool round(const ds::GraphShape& shape, std::size_t bytes) {
        if (!residency_.use(shape)) {
            require(executables_.contains(shape), "a resident shape lost its graphs");
            return false;
        }
        destroy(residency_.begin_build(&shape, free_), shape);
        const auto reused = std::min(pool_, bytes);
        pool_ -= reused;
        require(free_ >= bytes - reused, "the device ran out of memory");
        free_ -= bytes - reused;
        executables_.emplace(shape, bytes);
        destroy(residency_.finish_build(&shape, free_), shape);
        require(executables_.size() == residency_.resident(), "policy and executables disagree");
        return true;
    }

    [[nodiscard]] std::size_t free_bytes() const { return free_; }

    [[nodiscard]] std::size_t resident() const { return executables_.size(); }

private:
    void destroy(const std::optional<ds::GraphShape>& victim, const ds::GraphShape& current) {
        if (!victim) { return; }
        require(*victim != current, "the current shape was evicted");
        const auto at = executables_.find(*victim);
        require(at != executables_.end(), "a shape without graphs was evicted");
        pool_ += at->second;
        executables_.erase(at);
    }

    std::size_t free_;
    std::size_t pool_ = 0;
    std::map<ds::GraphShape, std::size_t> executables_;
    ds::GraphResidency residency_;
};

// Once every arm at every batch size has crossed the floor, the arms of a steady batch replay.
void test_arms_settle_at_the_floor() {
    Device device(570 * kMiB, 256 * kMiB);
    for (std::int32_t batch = 1; batch <= 16; ++batch) {
        for (std::int32_t width = 2; width <= 6; ++width) {
            require(device.round(shape(batch, width), 11 * kMiB), "a first use builds its graphs");
        }
    }
    require(device.resident() == 29, "the cache should keep what fits above the floor");
    require(device.free_bytes() + 11 * kMiB >= 256 * kMiB,
            "the floor allows one build's overshoot");
    const auto settled = device.free_bytes();
    int builds         = 0;
    for (int probe = 0; probe < 200; ++probe) {
        for (const std::int32_t batch : {1, 2, 3, 4}) {
            builds += device.round(shape(batch, 2 + probe % 5), 11 * kMiB) ? 1 : 0;
        }
    }
    require(builds == 20, "each shape of a mix that fits should be built once");
    require(device.free_bytes() == settled, "replacement should reuse the pooled memory");
}

// Replacements larger than their victims draw on the device only until the pool has slack.
void test_larger_replacements_stop_growing() {
    Device device(300 * kMiB, 256 * kMiB);
    for (std::int32_t batch = 1; batch <= 8; ++batch) {
        static_cast<void>(device.round(shape(batch, 2), 8 * kMiB));
    }
    for (int cycle = 0; cycle < 50; ++cycle) {
        for (std::int32_t batch = 1; batch <= 8; ++batch) {
            const std::size_t bytes = (batch % 2 == 0 ? 12 : 8) * kMiB;
            static_cast<void>(device.round(shape(batch, 3), bytes));
        }
    }
    require(device.free_bytes() >= 232 * kMiB, "mixed sizes should not erode the floor");
    require(device.resident() >= 2, "mixed sizes should not empty the cache");
}

void test_floor_and_allocation_failure() {
    ds::GraphResidency residency(100);
    const auto a = shape(1, 2);
    const auto b = shape(1, 3);
    require(residency.use(a) && !residency.begin_build(&a, 99), "the only shape must stay");
    require(residency.building() && !residency.finish_build(&a, 10) && !residency.building(),
            "growth cannot evict the shape being built");
    require(residency.use(b) && !residency.begin_build(&b, 100), "no eviction at the floor");
    require(!residency.finish_build(&b, 50), "crossing the floor waits for the next build");
    require(!residency.use(a), "a resident shape replays");
    require(residency.evict_oldest(&a) == b, "the other shape is the victim");
    require(!residency.evict_oldest(&a), "the shape being built is never a victim");
    residency.forget(a);
    require(residency.resident() == 0 && residency.use(a), "a forgotten shape is not resident");
    // A permanent graph protects no shape.
    require(residency.begin_build(nullptr, 0) == a, "a permanent graph may take any shape's room");
}

} // namespace

int main() try {
    test_arms_settle_at_the_floor();
    test_larger_replacements_stop_growing();
    test_floor_and_allocation_failure();
    return 0;
} catch (const std::exception& error) {

    std::cerr << error.what() << '\n';
    return 1;
}
