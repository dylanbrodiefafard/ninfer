#pragma once

#include <cstddef>
#include <cstdint>

namespace ninfer::runtime::expert_offload {

// One warm flex-slot assignment of a target's startup placement: the record `code` goes to flex
// slot `flex_slot`, as a mirror of a helper-owned record (mirror) or as a tail record. The target
// ranks the records by its own record value (Flash-Next: flex_value.h).
struct WarmFlexRecord {
    std::int32_t code;
    std::size_t flex_slot;
    bool mirror;
};

} // namespace ninfer::runtime::expert_offload
