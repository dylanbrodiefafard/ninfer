// Exact oracle of the decode publication word codec (expert_mailbox_protocol.h): every field
// round-trips over its whole range at the sequence bounds, out-of-range inputs never change
// another field, and the packet check accepts exactly the Work/Skip words of one packet.
#include "core/expert_mailbox_protocol.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using namespace ninfer;

namespace {
int failures = 0;

void require(bool valid, const char* message) {
    if (!valid && failures++ < 16) { std::fprintf(stderr, "FAIL %s\n", message); }
}

// The independent oracle: the word as the sum of each field times its bit position, from the
// layout in the protocol header.
std::uint64_t oracle(std::uint64_t sequence, std::uint64_t layer, std::uint64_t status,
                     std::uint64_t columns, std::uint64_t compact) {
    return sequence * (std::uint64_t{1} << 22) + (layer % 64) * (std::uint64_t{1} << 16) +
           (status % 4) * (std::uint64_t{1} << 14) + (columns % 128) * 128 + compact % 128;
}

constexpr std::array<ExpertDecodeStatus, 3> kStatuses{
    ExpertDecodeStatus::Work, ExpertDecodeStatus::Skip, ExpertDecodeStatus::Failed};
} // namespace

int main() {
    const std::array<std::uint64_t, 5> sequences{0, 1, (std::uint64_t{1} << 32) + 1,
                                                 0x2aaaaaaaaaaULL, kExpertSequenceLimit - 1};
    for (const std::uint64_t sequence : sequences) {
        for (std::uint32_t layer = 0; layer < 64; ++layer) {
            for (const ExpertDecodeStatus status : kStatuses) {
                for (std::uint32_t columns = 0; columns < 128; ++columns) {
                    for (std::uint32_t compact = 0; compact < 128; ++compact) {
                        const auto word =
                            expert_decode_word(sequence, layer, status, columns, compact);
                        require(word == oracle(sequence, layer, static_cast<std::uint32_t>(status),
                                               columns, compact),
                                "word differs from the oracle");
                        require(expert_decode_sequence(word) == sequence &&
                                    expert_decode_layer(word) == layer &&
                                    expert_decode_status(word) ==
                                        static_cast<std::uint32_t>(status) &&
                                    expert_decode_columns(word) == columns &&
                                    expert_decode_compact(word) == compact,
                                "field does not round-trip");
                        const bool expected =
                            status != ExpertDecodeStatus::Failed && compact <= columns &&
                            (status == ExpertDecodeStatus::Skip) == (compact == 0);
                        require(expert_decode_packet_valid(word, layer, columns) == expected,
                                "packet check disagrees with its definition");
                        require(!expert_decode_packet_valid(word, (layer + 1) % 64, columns) &&
                                    !expert_decode_packet_valid(word, layer, (columns + 1) % 128),
                                "packet check accepted another layer or width");
                        require(expert_decode_failed(word) ==
                                    (status == ExpertDecodeStatus::Failed),
                                "Failed status misclassified");
                    }
                }
            }
        }
    }
    // Out-of-range inputs are masked to their own field.
    const std::uint64_t sequence = (std::uint64_t{1} << 32) + 7;
    const auto reference         = expert_decode_word(sequence, 5, ExpertDecodeStatus::Work, 20, 9);
    require(expert_decode_word(sequence, 5, ExpertDecodeStatus::Work, 20, 9 + 128) == reference,
            "count 128 or more bled into another field");
    require(expert_decode_word(sequence, 5, ExpertDecodeStatus::Work, 20 + 128, 9) == reference,
            "columns 128 or more bled into another field");
    require(expert_decode_word(sequence, 5 + 64, ExpertDecodeStatus::Work, 20, 9) == reference,
            "layer 64 or more bled into another field");
    // Raw status 0 (never published) is not a packet and not Failed.
    const auto zero_status = reference & ~(std::uint64_t{3} << 14);
    require(expert_decode_status(zero_status) == 0 &&
                !expert_decode_packet_valid(zero_status, 5, 20) &&
                !expert_decode_failed(zero_status),
            "raw status 0 accepted");
    // The last usable sequence is kExpertSequenceLimit - 1; the limit itself no longer fits.
    require(expert_decode_sequence(
                expert_decode_word(kExpertSequenceLimit, 0, ExpertDecodeStatus::Work, 1, 1)) == 0,
            "sequence field wider than kExpertSequenceLimit");
    require(expert_prefill_ticket(kExpertSequenceLimit - 1, kExpertPrefillMaxRequests - 1) >> 20 ==
                kExpertSequenceLimit - 1,
            "prefill ticket of the last sequence overflows");
    if (failures != 0) {
        std::fprintf(stderr, "%d codec failures\n", failures);
        return EXIT_FAILURE;
    }
    std::puts("expert mailbox publication word codec=ok");
    return EXIT_SUCCESS;
}
