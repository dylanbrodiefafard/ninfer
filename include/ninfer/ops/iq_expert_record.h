#pragma once

// DeepSeek-V4.1-Flash routed-expert record: the joint byte layout of one expert's gate, up and down
// matrices, read by the RTX 5090 and R9700 expert Ops alike, so residency moves records byte for
// byte between the devices. The target's records hold the GGUF IQ codecs and MXFP4_E2M1; the DSpark
// drafter's hold MXFP4_E2M1. kIqExpertCodecs states which codecs the R9700 Op reads. Pure host
// constants with no device-runtime dependency; the per-device lane decode lives with each kernel.
//
// The authority is docs/maintainer/storage-layouts.md: Section 8 (`iq-lane-tiles-v1`) defines the
// planes, chunks and lane streams, and Section 8.5 the record, which the artifact stores as plane e
// of a layer's (or DSpark stage's) `routed_experts/gate_up` [E, 4608, 5120] and
// `routed_experts/down` [E, 5120, 2304] tensors. In brief:
//
//   record         the gate|up plane at byte 0, then the down plane, each in its own codec (the
//                  layer's codec pair); a plane is tiles of 16 local rows, tile m holding KB
//                  chunks, one per 256-K row segment, chunk (m, kb) at plane byte (m KB + kb) *
//                  chunk_bytes. A codec with a decode table (VQ4B6's books) stores one after the
//                  last chunk of every plane.
//   gate|up plane  288 tiles, KB = 20 (K = 5120). Local row rho < 8 of tile m is gate row
//                  8 m + rho and rho >= 8 is up row 8 m + rho - 8, so one tile yields eight
//                  complete intermediate rows.
//   down plane     320 tiles, KB = 9 (K = 2304). Local row rho of tile m is down row 16 m + rho.
//   chunk          the 16 rows' segments bit for bit (sixteen block_bytes) in lane
//                  streams: quad lane L = 4 g + t owns local rows g (r = 0) and g + 8 (r = 1) and,
//                  in every 32-K sub-block ib, the eight-weight group t; entry e = 2 ib + r names
//                  the lane's (row, sub-block) pair. Every stream starts 16-byte aligned, so a
//                  wave-wide load of a per-lane stream (16 or 8 bytes per lane) is one contiguous
//                  512- or 256-byte segment.
//
// --- Values -------------------------------------------------------------------------------------
//
// Every decoded weight equals its format's value exactly: IQ2 weights are d (2 s + 1) / 8 times a
// grid magnitude in {8, 25, 43} with its sign; IQ1_M weights are d (2 s + 1) / 8 times the integer
// 8 (g + delta) in {+-1, +-7, +-9} (g the iq1s grid value in {-1, 0, 1}, delta = +-1/8) (the GGUF
// dequantization, ggml-quants.c dequantize_row_*); MXFP4_E2M1 weights are 2^(s - 128) times the
// integer 2 e2m1 in {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}, s the sub-block's UE8M0 word, which
// a record holds only in the admitted range [0, 252] (the converter rejects others; the Op does
// not check); MXB3_BOOK64 weights are 2^(B - 134) (8 >> o) times an int8 book entry of magnitude at
// most 96, B the row segment's base word in [8, 252] (rejected and unchecked likewise) and o the
// sub-block's exponent offset in [0, 3]; VQ4B6_BOOK32 weights are vq4_row_scale(B) (5 + g) times an
// int8 value, B the row segment's base byte and g the sub-block's gain in [0, 3]. Each scale is
// exact in FP32, and every weight code is exact in int8.

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string_view>

namespace ninfer::ops {

// Expert geometry of DeepSeek-V4.1-Flash: hidden width H, intermediate width I, routed experts
// per layer and route entries per token (the router's top-k).
inline constexpr std::int32_t kIqExpertHidden         = 5120;
inline constexpr std::int32_t kIqExpertIntermediate   = 2304;
inline constexpr std::int32_t kIqCoreExpertsPerLayer  = 192;
inline constexpr std::int32_t kIqCodeExpertsPerLayer  = 224;
inline constexpr std::int32_t kIqExpertsPerLayer      = 320;
inline constexpr std::int32_t kIqExpertRoutesPerToken = 6;

// The DSpark drafter's routing (plans/deepseek-v4.1-flash.md Section 3.2): the 64 experts each
// stage keeps of its 128, three routes per token, at the same H and I.
inline constexpr std::int32_t kDsparkExpertsPerStage      = 64;
inline constexpr std::int32_t kDsparkExpertRoutesPerToken = 3;

/** The routing geometry of a set of records: the target's layers or the DSpark stages. */
enum class IqExpertRouting : std::uint8_t { Target, Dspark };

[[nodiscard]] constexpr std::int32_t iq_routing_experts(IqExpertRouting routing) {
    return routing == IqExpertRouting::Target ? kIqExpertsPerLayer : kDsparkExpertsPerStage;
}

[[nodiscard]] constexpr std::int32_t iq_routing_routes(IqExpertRouting routing) {
    return routing == IqExpertRouting::Target ? kIqExpertRoutesPerToken
                                              : kDsparkExpertRoutesPerToken;
}

/**
 * Storage codec of one record plane. Values index kIqExpertCodecs and never leave the process: an
 * artifact names codecs by numeric format and slug.
 */
enum class IqExpertCodec : std::uint8_t { Iq1M, Iq2Xxs, Iq2Xs, Mxfp4, Mxb3, Vq4b6 };

/**
 * What the loader, the placement and the Ops need to know of a codec apart from its lane decode.
 *
 *   slug             name in artifact bucket paths and pack tools
 *   block_bytes      bytes of one 256-weight row segment; a chunk is sixteen of them
 *   table_bytes      bytes of the decode table that ends each plane, after its last chunk
 *   helper           the gfx1201 Op has gate|up and down kernels for it; a record with a plane of
 *                    a codec without them lives on the 5090
 *   helper_default   those kernels passed their GPU qualification; until then a record with a plane
 *                    of the codec leaves the 5090 only on request (--expert-primary-pins)
 *   primary_service  5090 and R9700 seconds per encoded byte, relative to the read rate the
 *   helper_service   placement model gives that device
 */
struct IqExpertCodecTraits {
    std::string_view slug;
    std::int64_t block_bytes;
    std::int64_t table_bytes;
    bool helper;
    bool helper_default;
    double primary_service;
    double helper_service;
};

/**
 * In IqExpertCodec order. The MXFP4 and MXB3 primary factors are their measured 5090 time per
 * expert at one token (IQ2_XS 9.5 us, MXFP4 14.2, MXB3 11.6) over their bytes, relative to IQ2_XS;
 * at eight tokens they are about a tenth lower.
 *
 * Their helper factors are the R9700 Op's time per record byte over IQ2_XS's in routed calls with
 * 40 owned experts per layer (2026-12-21, two legs within 3.1%): MXB3   0.830 at 4 tokens, 0.828 at
 * 12 MXFP4  0.796 at 4 tokens, 0.809 at 12; alone in gate|up 0.801 and 0.817, in down 0.738 and
 * 0.746 One factor serves both planes, so a lone MXFP4 down plane is charged about 8% too much.
 * IQ1_M and IQ2_XXS were not timed against IQ2_XS.
 */
inline constexpr IqExpertCodecTraits kIqExpertCodecs[]{
    {"iq1_m", 56, 0, true, true, 1.0, 1.0},   {"iq2_xxs", 66, 0, true, true, 1.0, 1.0},
    {"iq2_xs", 74, 0, true, true, 1.0, 1.0},  {"mxfp4", 136, 0, true, false, 0.81, 0.80},
    {"mxb3", 105, 0, true, true, 0.86, 0.83}, {"vq4b6", 57, 4096, true, false, 1.0, 1.0},
};
inline constexpr std::size_t kIqExpertCodecCount = std::size(kIqExpertCodecs);
static_assert(kIqExpertCodecs[static_cast<std::size_t>(IqExpertCodec::Mxfp4)].slug == "mxfp4");

[[nodiscard]] constexpr const IqExpertCodecTraits& iq_codec_traits(IqExpertCodec codec) {
    return kIqExpertCodecs[static_cast<std::size_t>(codec)];
}

/** Record counts by codec of one projection (gate|up or down). */
using IqCodecCounts = std::array<std::int32_t, kIqExpertCodecCount>;

/** The codecs of a layer's records: gate and up always share one; down has its own. */
struct IqExpertCodecPair {
    IqExpertCodec gate_up = IqExpertCodec::Iq1M;
    IqExpertCodec down    = IqExpertCodec::Iq1M;

    [[nodiscard]] constexpr auto operator<=>(const IqExpertCodecPair&) const = default;
};

/** A set of codecs, by IqExpertCodec. */
using IqCodecSet = std::array<bool, kIqExpertCodecCount>;

/** The codecs the helper Op has kernels for. */
inline constexpr IqCodecSet kIqHelperCodecs = [] {
    IqCodecSet codecs{};
    for (std::size_t c = 0; c < codecs.size(); ++c) { codecs[c] = kIqExpertCodecs[c].helper; }
    return codecs;
}();

/** Whether `codecs` holds both planes' codecs. A helper owns or copies only such records. */
[[nodiscard]] constexpr bool iq_reads_pair(const IqCodecSet& codecs, IqExpertCodecPair pair) {
    return codecs[static_cast<std::size_t>(pair.gate_up)] &&
           codecs[static_cast<std::size_t>(pair.down)];
}

enum class IqExpertSchedule : std::uint8_t { Homogeneous, Mixed };

inline constexpr std::int32_t kIqTileRows    = 16;
inline constexpr std::int32_t kIqSuperK      = 256;
inline constexpr std::int32_t kIqGateUpTiles = 2 * kIqExpertIntermediate / kIqTileRows; // 288
inline constexpr std::int32_t kIqGateUpKb    = kIqExpertHidden / kIqSuperK;             // 20
inline constexpr std::int32_t kIqDownTiles   = kIqExpertHidden / kIqTileRows;           // 320
inline constexpr std::int32_t kIqDownKb      = kIqExpertIntermediate / kIqSuperK;       // 9

// Record base addresses are aligned to this many bytes.
inline constexpr std::int64_t kIqRecordAlignment = 256;

[[nodiscard]] constexpr std::int64_t iq_expert_chunk_bytes(IqExpertCodec codec) {
    return kIqTileRows * iq_codec_traits(codec).block_bytes;
}

[[nodiscard]] constexpr std::int64_t iq_gate_up_plane_bytes(IqExpertCodec codec) {
    return std::int64_t{kIqGateUpTiles} * kIqGateUpKb * iq_expert_chunk_bytes(codec) +
           iq_codec_traits(codec).table_bytes;
}

[[nodiscard]] constexpr std::int64_t iq_down_plane_bytes(IqExpertCodec codec) {
    return std::int64_t{kIqDownTiles} * kIqDownKb * iq_expert_chunk_bytes(codec) +
           iq_codec_traits(codec).table_bytes;
}

[[nodiscard]] constexpr std::int64_t iq_expert_record_bytes(IqExpertCodecPair pair) {
    return iq_gate_up_plane_bytes(pair.gate_up) + iq_down_plane_bytes(pair.down);
}

/**
 * The most codecs one pack's records may use. The mixed schedule counts jobs per codec slot in one
 * 64-bit word, and its kernels know slots only.
 */
inline constexpr std::size_t kIqPackCodecs = 6;

/**
 * The codec of each slot, all distinct. A codec below kIqPackCodecs has the slot of its own value
 * unless a pack's codec above that range takes the slot of one the pack does not use.
 */
struct IqCodecSlots {
    std::array<IqExpertCodec, kIqPackCodecs> codecs = [] {
        std::array<IqExpertCodec, kIqPackCodecs> first{};
        for (std::size_t slot = 0; slot < first.size(); ++slot) {
            first[slot] = static_cast<IqExpertCodec>(slot);
        }
        return first;
    }();

    /** The codec's slot, or kIqPackCodecs without one. */
    [[nodiscard]] constexpr std::size_t find(IqExpertCodec codec) const {
        std::size_t slot = 0;
        while (slot < codecs.size() && codecs[slot] != codec) { ++slot; }
        return slot;
    }

    /** Whether every codec that `counts` names has a slot. */
    [[nodiscard]] constexpr bool cover(const IqCodecCounts& counts) const {
        for (std::size_t c = 0; c < counts.size(); ++c) {
            if (counts[c] != 0 && find(static_cast<IqExpertCodec>(c)) == codecs.size()) {
                return false;
            }
        }
        return true;
    }
};

/** Slots for the codecs a pack uses; std::invalid_argument for more than kIqPackCodecs. */
[[nodiscard]] constexpr IqCodecSlots iq_codec_slots(const IqCodecSet& used) {
    IqCodecSlots slots;
    std::size_t free = 0;
    for (std::size_t c = kIqPackCodecs; c < used.size(); ++c) {
        if (!used[c]) { continue; }
        while (free < kIqPackCodecs && used[free]) { ++free; }
        if (free == kIqPackCodecs) {
            throw std::invalid_argument("a pack may use at most six expert codecs");
        }
        slots.codecs[free++] = static_cast<IqExpertCodec>(c);
    }
    return slots;
}

/** Slots for the codecs of a pack's records. */
[[nodiscard]] constexpr IqCodecSlots iq_codec_slots(std::span<const IqExpertCodecPair> records) {
    IqCodecSet used{};
    for (const auto pair : records) {
        used[static_cast<std::size_t>(pair.gate_up)] = true;
        used[static_cast<std::size_t>(pair.down)]    = true;
    }
    return iq_codec_slots(used);
}

/**
 * Immutable row metadata of the mixed schedule: the gate|up slot in bits [0, 8), the down slot in
 * [8, 16) and the down plane's offset in the record, in units of kIqRecordAlignment, in [16, 32).
 * std::invalid_argument for a codec without a slot.
 */
[[nodiscard]] constexpr std::int32_t iq_expert_codec_tag(IqExpertCodecPair pair,
                                                         const IqCodecSlots& slots) {
    const auto gate_up = slots.find(pair.gate_up);
    const auto down    = slots.find(pair.down);
    if (gate_up == kIqPackCodecs || down == kIqPackCodecs) {
        throw std::invalid_argument("expert codec without a slot");
    }
    const auto offset =
        static_cast<std::uint32_t>(iq_gate_up_plane_bytes(pair.gate_up) / kIqRecordAlignment);
    return static_cast<std::int32_t>(static_cast<std::uint32_t>(gate_up) |
                                     (static_cast<std::uint32_t>(down) << 8) | (offset << 16));
}

static_assert([] {
    for (std::size_t c = 0; c < kIqExpertCodecCount; ++c) {
        const auto bytes = iq_gate_up_plane_bytes(static_cast<IqExpertCodec>(c));
        if (bytes % kIqRecordAlignment != 0 || bytes / kIqRecordAlignment > 0xFFFF) {
            return false;
        }
    }
    return true;
}());

/** The largest record a helper bank can hold. */
inline constexpr std::int64_t kIqMaxHelperRecordBytes = [] {
    std::int64_t bytes = 0;
    for (std::size_t c = 0; c < kIqExpertCodecCount; ++c) {
        const auto codec = static_cast<IqExpertCodec>(c);
        if (kIqExpertCodecs[c].helper) {
            bytes = std::max(bytes, iq_expert_record_bytes({codec, codec}));
        }
    }
    return bytes;
}();

// The record byte classes of the GGUF's eight layer codec pairs.
static_assert(iq_expert_record_bytes({IqExpertCodec::Iq1M, IqExpertCodec::Iq1M}) == 7741440);
static_assert(iq_expert_record_bytes({IqExpertCodec::Iq2Xs, IqExpertCodec::Iq2Xs}) == 10229760);
static_assert(iq_expert_record_bytes({IqExpertCodec::Iq2Xxs, IqExpertCodec::Iq1M}) == 8663040);
// The DSpark record class.
static_assert(iq_expert_record_bytes({IqExpertCodec::Mxfp4, IqExpertCodec::Mxfp4}) == 18800640);

} // namespace ninfer::ops
