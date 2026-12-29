#pragma once

#include "targets/mistral5/impl/leaf.h"

#include "artifact/reader.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

/**
 * Reads whole records of `record_bytes` from the record range `file` into the matching
 * destinations, each a device or pinned host address, with direct parallel reads. Returns after
 * every copy has completed. record_bytes is a multiple of Reader::direct_io_alignment. Throws
 * artifact::ArtifactError on a short or failed read and propagates CUDA failures.
 */
void read_expert_records(artifact::Reader& reader, const artifact::FileRange& file,
                         std::size_t record_bytes, std::span<const std::int64_t> records,
                         std::span<std::byte* const> destinations);

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
