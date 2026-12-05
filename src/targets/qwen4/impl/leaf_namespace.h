#pragma once

// The leaf namespace alone (leaf.h): family headers that name no geometry include this instead of
// leaf.h, so the translation units that compile no geometry (the HIP helper, the host-only helper
// tests) need only NINFER_QWEN4_LEAF_NS.

#ifndef NINFER_QWEN4_LEAF_NS
#    error "a Qwen4 family header needs its leaf: NINFER_QWEN4_LEAF_NS (targets/qwen4/impl/leaf.h)"
#endif
