#pragma once

// The drafter feature tap of a Qwen4-family leaf. Leaf geometry headers include this before the
// family composition (config.h), which reads Geometry::dflash_feature_tap.

#include "targets/qwen4/impl/leaf_namespace.h"

#include <cstdint>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// Which target activation a DFlash2 feature slot holds for its configured target layer L. A
// drafter checkpoint names only L; on a hyper-connection target the reduction of the four residual
// streams is a separate fact of how the drafter was trained, and a wrong one lowers acceptance
// with no other symptom.
//   StreamMean     the mean of the four residual streams after layer L's MoE inject;
//   NextMixerRead  the output of layer L + 1's mixer hyper-connection read: the normalized,
//                  sigmoid-gated stream mix that layer L + 1's attention or GDN mixer consumes.
enum class DflashFeatureTap : std::uint8_t { StreamMean, NextMixerRead };

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
