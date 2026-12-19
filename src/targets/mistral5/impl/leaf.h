#pragma once

// Leaf selection of the Mistral 5 family runtime (src/targets/mistral5, plans/mistral5-nano.md
// Section 3). As with the Qwen4 family, the family source is compiled once per leaf target: every
// translation unit that includes a family header is compiled for exactly one leaf, whose build
// defines (ninfer_mistral5_leaf in src/targets/mistral5/CMakeLists.txt)
//
//   NINFER_MISTRAL5_LEAF_NS        the leaf's namespace under ninfer::targets, which holds that
//                                  leaf's instantiation of every family type;
//   NINFER_MISTRAL5_LEAF_GEOMETRY  the leaf's geometry header, which defines struct Geometry and
//                                  enum class FfnKind in that namespace;
//   NINFER_MISTRAL5_LEAF_MODEL     the header of the leaf's LoadedModel, the resident model the
//                                  forward pass reads.

#ifndef NINFER_MISTRAL5_LEAF_NS
#    error "a Mistral 5 family header needs its leaf: NINFER_MISTRAL5_LEAF_NS"
#endif
#ifndef NINFER_MISTRAL5_LEAF_GEOMETRY
#    error "a Mistral 5 family header needs its leaf geometry: NINFER_MISTRAL5_LEAF_GEOMETRY"
#endif

#include NINFER_MISTRAL5_LEAF_GEOMETRY
