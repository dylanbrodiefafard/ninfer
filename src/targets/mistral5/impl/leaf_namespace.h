#pragma once

// The leaf namespace alone (leaf.h): family headers that name no geometry include this instead of
// leaf.h, so the HIP translation unit of the expert helper, which cannot include the leaf's
// geometry header (it reaches CUDA headers), needs only NINFER_MISTRAL5_LEAF_NS.

#ifndef NINFER_MISTRAL5_LEAF_NS
#    error "a Mistral 5 family header needs its leaf: NINFER_MISTRAL5_LEAF_NS (impl/leaf.h)"
#endif
