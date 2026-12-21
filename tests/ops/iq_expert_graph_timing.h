#pragma once

#include "ninfer/ops/iq_expert_record.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <span>

namespace ninfer::test {

inline constexpr int kIqTimingWidth          = 224;
inline constexpr std::uint64_t kIqTimingSeed = 6138;

// The same eight record IDs and six original route slots on both backends. Non-leading IDs
// receive sparse routes; allocating a bucket without routing to it measures the empty launches.
class IqGraphTiming {
public:
    IqGraphTiming(int groups, bool empty) : groups_(groups), empty_(empty) {
        constexpr std::array codecs{ops::IqExpertCodec::Iq1M, ops::IqExpertCodec::Iq2Xxs,
                                    ops::IqExpertCodec::Iq2Xs};
        for (int i = 0; i < static_cast<int>(pairs_.size()); ++i) {
            const auto codec                    = codecs[static_cast<std::size_t>(i % groups)];
            pairs_[static_cast<std::size_t>(i)] = {codec, codec};
        }
    }

    [[nodiscard]] std::span<const ops::IqExpertCodecPair> mixed() const {
        return groups_ == 1 ? std::span<const ops::IqExpertCodecPair>{}
                            : std::span<const ops::IqExpertCodecPair>{pairs_};
    }

    template <typename Ids>
    void route(Ids& ids, std::int32_t inactive) {
        distinct_bytes_ = 0;
        std::array<bool, 8> touched{};
        constexpr std::size_t routes = 6;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto token = i / routes;
            const auto slot  = i % routes;
            const auto id    = (token + slot) % pairs_.size();
            if ((slot >= 3 && token % 7 != 0) ||
                (empty_ && id % static_cast<std::size_t>(groups_) != 0)) {
                ids[i] = inactive;
            } else {
                ids[i] = kIqTimingWidth - static_cast<int>(pairs_.size()) + static_cast<int>(id);
                touched[id] = true;
            }
        }
        for (std::size_t i = 0; i < pairs_.size(); ++i) {
            if (touched[i]) { distinct_bytes_ += ops::iq_expert_record_bytes(pairs_[i]); }
        }
    }

    template <typename Launch, typename Sync>
    void measure(int tokens, Launch launch, Sync sync) const {
        constexpr int warm     = 8;
        constexpr int measured = 64;
        for (int i = 0; i < warm; ++i) { launch(); }
        sync();
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < measured; ++i) { launch(); }
        sync();
        const double us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                .count() /
            measured;
        std::printf(
            "graph T=%d groups=%d empty=%d distinct_encoded_bytes=%lld us_per_replay=%.4f\n",
            tokens, groups_, static_cast<int>(empty_), static_cast<long long>(distinct_bytes_), us);
    }

private:
    int groups_;
    bool empty_;
    std::array<ops::IqExpertCodecPair, 8> pairs_{};
    std::int64_t distinct_bytes_ = 0;
};
} // namespace ninfer::test
