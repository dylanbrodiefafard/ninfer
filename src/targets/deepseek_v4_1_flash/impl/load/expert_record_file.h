#pragma once

#include "artifact/reader.h"
#include "ninfer/ops/iq_expert_record.h"

namespace ninfer::targets::deepseek_v4_1_flash {

// The exact two disjoint file ranges and codecs of one selected router row.
struct ExpertRecordFile {
    artifact::FileRange gate_up;
    artifact::FileRange down;
    ops::IqExpertCodecPair codecs;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
