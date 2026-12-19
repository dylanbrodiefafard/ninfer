#pragma once

// Leaf selection of the Qwen4 family runtime (src/targets/qwen4). As with the Qwen3.6 family
// runtime, the family source is compiled once per leaf target: every translation unit that
// includes a family header is compiled for exactly one leaf, whose build defines
// (ninfer_qwen4_leaf_definitions in src/targets/qwen4/CMakeLists.txt)
//
//   NINFER_QWEN4_LEAF_NS        the leaf's namespace under ninfer::targets, which holds that
//                               leaf's instantiation of every family type;
//   NINFER_QWEN4_LEAF_GEOMETRY  the leaf's geometry header, which defines struct Geometry in that
//                               namespace and the NINFER_QWEN4_LEAF_EXPERT_HELPER and
//                               NINFER_QWEN4_LEAF_RESIDENT_EXPERTS traits (0 or 1 each);
//   NINFER_QWEN4_LEAF_MODEL     for a leaf with a binder, the header of its LoadedModel, the
//                               resident model the Program reads;
//   NINFER_QWEN4_LEAF_PACKAGE   for a registered leaf, its package header, which declares the
//                               leaf's EngineProgram
//                               (runtime/engine/paged_program/engine_program_surface.inc).
//
// Distinct namespaces make each leaf's instantiation a distinct set of entities, so several
// leaves link into one binary without an ODR conflict.

#include "targets/qwen4/impl/leaf_namespace.h"

#ifndef NINFER_QWEN4_LEAF_GEOMETRY
#    error "a Qwen4 family header needs its leaf geometry: NINFER_QWEN4_LEAF_GEOMETRY"
#endif

#include NINFER_QWEN4_LEAF_GEOMETRY

#if !defined(NINFER_QWEN4_LEAF_EXPERT_HELPER)
#    error "the Qwen4 leaf geometry header must define NINFER_QWEN4_LEAF_EXPERT_HELPER (0 or 1)"
#endif
#if !defined(NINFER_QWEN4_LEAF_RESIDENT_EXPERTS)
#    error "the Qwen4 leaf geometry header must define NINFER_QWEN4_LEAF_RESIDENT_EXPERTS (0 or 1)"
#endif
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS && NINFER_QWEN4_LEAF_EXPERT_HELPER
#    error "a Qwen4 leaf with resident experts has no expert helper"
#endif

// The routed-expert placement. A leaf with the resident trait copies every record that fits after
// the decode graphs are uploaded into a fixed VRAM slot once at startup, and reads the coldest
// remainder by its Geometry::expert_placement_prior from mapped host memory; the expert table
// never changes, and rounds run no cache Op (runtime/resident_experts.h). Every other leaf keeps
// all records in pinned host memory behind the VRAM slot cache that admits them on demand
// (runtime/expert_residency.h), with F3 flex slots over idle KV extents. As with the helper, the
// choice is a macro because the two placements give Program and its users different members.
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
#    define NINFER_QWEN4_RESIDENT_EXPERTS 1
#endif

// The gfx1201 expert helper (optional helper placement, mirrors, F3 flex refill, residency
// exchange and the helper join) is compiled only for a leaf whose trait enables it, in a build
// with the HIP helper enabled. Every includer of a family header sees the same choice, so the
// optional members of Forward and Program have one layout per leaf.
#if defined(NINFER_ENABLE_HIP_EXPERT_HELPER) && NINFER_QWEN4_LEAF_EXPERT_HELPER
#    define NINFER_QWEN4_EXPERT_HELPER 1
#endif
