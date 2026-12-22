#pragma once

#include "artifact/reader.h"
#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/program.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer::parity {

struct ResidentRecordCounts {
    std::size_t records = 0;
    std::uint64_t bytes = 0;
};

// Reads every target expert record of a settled static helper pair back once from each card that
// holds it (owner or startup mirror), at the address the card's kernels read, and compares both
// planes with the artifact. Also compares the codec pair the kernels would decode each record with
// against the inventory, in the decode and the prefill schedule. No routing is involved, so rarely
// used experts are covered. DSpark records are outside the check. A mismatch throws
// std::runtime_error naming the card, layer and source expert.
//
// Returns the records and bytes checked on the primary, the hot and the cold helper. The Program
// must have no round in flight.
[[nodiscard]] std::array<ResidentRecordCounts, 3>
check_resident_records(targets::deepseek_v4_1_flash::Program& program,
                       const artifact::Reader& reader,
                       const targets::deepseek_v4_1_flash::ExpertRecordFiles& files);

} // namespace ninfer::parity
