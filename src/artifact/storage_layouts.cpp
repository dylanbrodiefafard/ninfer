#include "artifact/reader.h"

#include <limits>

namespace ninfer::artifact {
namespace {

constexpr std::uint64_t kTensorAlignment = 256;
constexpr std::uint64_t kKAlignment      = 128;

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw ArtifactError(std::string(label) + " overflows u64");
    }
    return a + b;
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw ArtifactError(std::string(label) + " overflows u64");
    }
    return a * b;
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment, std::string_view label) {
    const auto biased = checked_add(value, alignment - 1, label);
    return biased / alignment * alignment;
}

struct QuantGeometry {
    std::uint64_t group_size;
    std::uint64_t base_bytes_per_group;
    std::uint64_t high_bytes_per_group;
};

QuantGeometry quant_geometry(NumericFormat format) {
    switch (format) {
    case NumericFormat::Q4G64_F16S:
        return {64, 32, 0};
    case NumericFormat::Q5G64_F16S:
        return {64, 32, 8};
    case NumericFormat::Q6G64_F16S:
        return {64, 32, 16};
    case NumericFormat::W8G32_F16S:
        return {32, 32, 0};
    default:
        throw ArtifactError("row-split-k128-v1 requires a grouped quantized format");
    }
}

constexpr std::uint64_t kSuperBlockK = 256;

// Bytes of one 256-weight row segment of a format that `layout` admits: a GGUF super-block
// (ggml-common.h block_iq1_m, block_iq2_xxs, block_iq2_xs, block_q5_K), the MXFP4_E2M1
// segment of eight UE8M0 scales and 128 code bytes (storage-layouts.md Section 8.6), the
// MXB3_BOOK64 segment of a base word, eight descriptors and 96 code bytes (Section 8.7), or the
// VQ4B6_BOOK32 or VQ4B7_BOOK16 segment of a base byte, eight descriptors and 48 or 56 code bytes
// (Sections 8.8 and 8.9).
std::uint64_t ggml_block_bytes(NumericFormat format, StorageLayout layout) {
    if (layout == StorageLayout::IqLaneTilesV1) {
        switch (format) {
        case NumericFormat::GGML_IQ1_M:
            return 56;
        case NumericFormat::GGML_IQ2_XXS:
            return 66;
        case NumericFormat::GGML_IQ2_XS:
            return 74;
        case NumericFormat::MXFP4_E2M1:
            return 136;
        case NumericFormat::MXB3_BOOK64:
            return 105;
        case NumericFormat::VQ4B6_BOOK32:
            return 57;
        case NumericFormat::VQ4B7_BOOK16:
            return 65;
        default:
            throw ArtifactError("iq-lane-tiles-v1 requires GGML_IQ1_M, GGML_IQ2_XXS, GGML_IQ2_XS, "
                                "MXFP4_E2M1, MXB3_BOOK64, VQ4B6_BOOK32, or VQ4B7_BOOK16");
        }
    }
    if (format != NumericFormat::GGML_Q5_K) {
        throw ArtifactError("ggml-block-rows-v1 requires GGML_Q5_K");
    }
    return 176;
}

std::uint64_t direct_word_bytes(NumericFormat format) {
    switch (format) {
    case NumericFormat::BF16:
        return 2;
    case NumericFormat::FP32:
    case NumericFormat::I32:
        return 4;
    default:
        throw ArtifactError("contiguous-le-v1 requires BF16, FP32, or I32");
    }
}

} // namespace

std::string_view format_name(NumericFormat format) noexcept {
    switch (format) {
    case NumericFormat::BF16:
        return "BF16";
    case NumericFormat::FP32:
        return "FP32";
    case NumericFormat::I32:
        return "I32";
    case NumericFormat::Q4G64_F16S:
        return "Q4G64_F16S";
    case NumericFormat::Q5G64_F16S:
        return "Q5G64_F16S";
    case NumericFormat::Q6G64_F16S:
        return "Q6G64_F16S";
    case NumericFormat::W8G32_F16S:
        return "W8G32_F16S";
    case NumericFormat::NVFP4:
        return "NVFP4";
    case NumericFormat::FP8_E4M3FN_ROW_BF16S:
        return "FP8_E4M3FN_ROW_BF16S";
    case NumericFormat::F3G32_E4M3FN:
        return "F3G32_E4M3FN";
    case NumericFormat::E2M1G16_E4M3FN:
        return "E2M1G16_E4M3FN";
    case NumericFormat::GGML_IQ1_M:
        return "GGML_IQ1_M";
    case NumericFormat::GGML_IQ2_XXS:
        return "GGML_IQ2_XXS";
    case NumericFormat::GGML_IQ2_XS:
        return "GGML_IQ2_XS";
    case NumericFormat::GGML_Q5_K:
        return "GGML_Q5_K";
    case NumericFormat::MXFP4_E2M1:
        return "MXFP4_E2M1";
    case NumericFormat::MXB3_BOOK64:
        return "MXB3_BOOK64";
    case NumericFormat::VQ4B6_BOOK32:
        return "VQ4B6_BOOK32";
    case NumericFormat::VQ4B7_BOOK16:
        return "VQ4B7_BOOK16";
    }
    return {};
}

std::string_view layout_name(StorageLayout layout) noexcept {
    switch (layout) {
    case StorageLayout::ContiguousLeV1:
        return "contiguous-le-v1";
    case StorageLayout::RowSplitK128V1:
        return "row-split-k128-v1";
    case StorageLayout::BlockScaleK16M128x4V1:
        return "blockscale-k16-m128x4-v1";
    case StorageLayout::RowScaleV1:
        return "row-scale-v1";
    case StorageLayout::MoeExpertTilesV1:
        return "moe-expert-tiles-v1";
    case StorageLayout::IqLaneTilesV1:
        return "iq-lane-tiles-v1";
    case StorageLayout::GgmlBlockRowsV1:
        return "ggml-block-rows-v1";
    }
    return {};
}

std::string_view encoding_name(ResourceEncoding encoding) noexcept {
    switch (encoding) {
    case ResourceEncoding::RawBytesV1:
        return "raw-bytes-v1";
    }
    return {};
}

std::uint64_t tensor_alignment(StorageLayout) noexcept { return kTensorAlignment; }

std::uint64_t resource_alignment(ResourceEncoding) noexcept { return 1; }

std::uint64_t tensor_encoded_size(StorageLayout layout, NumericFormat format,
                                  std::span<const std::uint64_t> shape) {
    if (layout == StorageLayout::ContiguousLeV1) {
        if (shape.size() > 16) {
            throw ArtifactError("contiguous-le-v1 supports rank 0 through 16");
        }
        std::uint64_t elements = 1;
        for (const auto dim : shape) {
            if (dim == 0) { throw ArtifactError("tensor shape dimensions must be positive"); }
            elements = checked_mul(elements, dim, "tensor element count");
        }
        return checked_mul(elements, direct_word_bytes(format), "tensor encoded size");
    }

    if (layout == StorageLayout::RowSplitK128V1) {
        if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) {
            throw ArtifactError("row-split-k128-v1 requires a positive rank-two shape");
        }
        return row_split_geometry(format, shape).encoded_bytes;
    }
    if (layout == StorageLayout::BlockScaleK16M128x4V1) {
        return block_scale_geometry(format, shape).encoded_bytes;
    }
    if (layout == StorageLayout::RowScaleV1) {
        return row_scale_geometry(format, shape).encoded_bytes;
    }
    if (layout == StorageLayout::MoeExpertTilesV1) {
        return expert_tiles_geometry(format, shape).encoded_bytes;
    }
    if (layout == StorageLayout::IqLaneTilesV1) {
        return iq_lane_tiles_geometry(format, shape).encoded_bytes;
    }
    if (layout == StorageLayout::GgmlBlockRowsV1) {
        return ggml_block_rows_geometry(format, shape).encoded_bytes;
    }
    throw ArtifactError("unknown tensor layout");
}

RowSplitGeometry row_split_geometry(NumericFormat format, std::span<const std::uint64_t> shape) {
    if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) {
        throw ArtifactError("row-split-k128-v1 requires a positive rank-two shape");
    }
    const auto format_geometry = quant_geometry(format);
    RowSplitGeometry out;
    out.rows                 = shape[0];
    out.columns              = shape[1];
    out.padded_columns       = align_up(shape[1], kKAlignment, "padded K");
    out.group_size           = format_geometry.group_size;
    out.groups_per_row       = out.padded_columns / out.group_size;
    out.low_bytes_per_group  = format_geometry.base_bytes_per_group;
    out.high_bytes_per_group = format_geometry.high_bytes_per_group;
    const auto groups        = checked_mul(out.rows, out.groups_per_row, "physical group count");
    out.low_plane_bytes      = checked_mul(groups, out.low_bytes_per_group, "base plane bytes");
    out.high_plane_bytes     = checked_mul(groups, out.high_bytes_per_group, "high plane bytes");
    out.scale_plane_bytes    = checked_mul(groups, 2, "scale plane bytes");
    out.high_plane_offset    = align_up(out.low_plane_bytes, kTensorAlignment, "high plane offset");
    const auto aligned_high =
        align_up(out.high_plane_bytes, kTensorAlignment, "scale plane alignment");
    out.scale_plane_offset = checked_add(out.high_plane_offset, aligned_high, "scale plane offset");
    out.encoded_bytes =
        checked_add(out.scale_plane_offset, out.scale_plane_bytes, "tensor encoded size");
    return out;
}

BlockScaleGeometry block_scale_geometry(NumericFormat format,
                                        std::span<const std::uint64_t> shape) {
    if (format != NumericFormat::NVFP4) {
        throw ArtifactError("blockscale-k16-m128x4-v1 requires NVFP4");
    }
    if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) {
        throw ArtifactError("blockscale-k16-m128x4-v1 requires a positive rank-two shape");
    }
    if (shape[0] % 128 != 0 || shape[1] % 64 != 0) {
        throw ArtifactError(
            "blockscale-k16-m128x4-v1 requires N divisible by 128 and K divisible by 64");
    }

    BlockScaleGeometry out;
    out.rows             = shape[0];
    out.columns          = shape[1];
    out.groups_per_row   = shape[1] / 16;
    out.k_tiles          = shape[1] / 64;
    const auto elements  = checked_mul(out.rows, out.columns, "NVFP4 element count");
    out.code_plane_bytes = elements / 2;
    out.scale_plane_offset =
        align_up(out.code_plane_bytes, kTensorAlignment, "NVFP4 scale plane offset");
    out.scale_plane_bytes = elements / 16;
    out.weight_divisor_offset =
        checked_add(out.scale_plane_offset, out.scale_plane_bytes, "NVFP4 weight divisor offset");
    out.encoded_bytes = checked_add(out.weight_divisor_offset, 4, "NVFP4 tensor encoded size");
    return out;
}

RowScaleGeometry row_scale_geometry(NumericFormat format, std::span<const std::uint64_t> shape) {
    if (format != NumericFormat::FP8_E4M3FN_ROW_BF16S) {
        throw ArtifactError("row-scale-v1 requires FP8_E4M3FN_ROW_BF16S");
    }
    if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) {
        throw ArtifactError("row-scale-v1 requires a positive rank-two shape");
    }

    RowScaleGeometry out;
    out.rows             = shape[0];
    out.columns          = shape[1];
    out.code_plane_bytes = checked_mul(out.rows, out.columns, "FP8 element count");
    out.scale_plane_offset =
        align_up(out.code_plane_bytes, kTensorAlignment, "FP8 scale plane offset");
    out.scale_plane_bytes = checked_mul(out.rows, 2, "FP8 scale plane bytes");
    out.encoded_bytes =
        checked_add(out.scale_plane_offset, out.scale_plane_bytes, "FP8 tensor encoded size");
    return out;
}

ExpertTilesGeometry expert_tiles_geometry(NumericFormat format,
                                          std::span<const std::uint64_t> shape) {
    // A chunk covers 32 rows by 128 K: one E4M3FN scale per group, then the codes.
    constexpr std::uint64_t kChunkRows      = 32;
    constexpr std::uint64_t kChunkK         = 128;
    constexpr std::uint64_t kGateUpTileRows = 16;
    std::uint64_t code_bits                 = 0;
    std::uint64_t group                     = 0;
    if (format == NumericFormat::F3G32_E4M3FN) {
        code_bits = 3;
        group     = 32;
    } else if (format == NumericFormat::E2M1G16_E4M3FN) {
        code_bits = 4;
        group     = 16;
    } else {
        throw ArtifactError("moe-expert-tiles-v1 requires F3G32_E4M3FN or E2M1G16_E4M3FN");
    }
    if (shape.size() != 3 || shape[0] == 0 || shape[1] == 0 || shape[2] == 0) {
        throw ArtifactError("moe-expert-tiles-v1 requires a positive rank-three shape");
    }
    if (shape[1] % kChunkK != 0 || shape[2] % kChunkK != 0) {
        throw ArtifactError(
            "moe-expert-tiles-v1 requires hidden and intermediate divisible by 128");
    }

    ExpertTilesGeometry out;
    out.experts                            = shape[0];
    out.hidden                             = shape[1];
    out.intermediate                       = shape[2];
    constexpr std::uint64_t chunk_elements = kChunkRows * kChunkK;
    out.chunk_bytes    = chunk_elements / group + chunk_elements * code_bits / 8;
    out.gate_up_chunks = checked_mul(out.intermediate / kGateUpTileRows, out.hidden / kChunkK,
                                     "expert gate|up chunks");
    out.down_chunks =
        checked_mul(out.hidden / kChunkRows, out.intermediate / kChunkK, "expert down chunks");
    const auto chunks = checked_add(out.gate_up_chunks, out.down_chunks, "expert chunks");
    out.record_bytes  = align_up(checked_mul(chunks, out.chunk_bytes, "expert record bytes"),
                                 kTensorAlignment, "expert record bytes");
    out.encoded_bytes = checked_mul(out.experts, out.record_bytes, "expert tensor encoded size");
    return out;
}

IqLaneTilesGeometry iq_lane_tiles_geometry(NumericFormat format,
                                           std::span<const std::uint64_t> shape) {
    constexpr std::uint64_t kTileRows = 16;
    const auto block_bytes            = ggml_block_bytes(format, StorageLayout::IqLaneTilesV1);
    if (shape.size() != 3 || shape[0] == 0 || shape[1] == 0 || shape[2] == 0) {
        throw ArtifactError("iq-lane-tiles-v1 requires a positive rank-three shape");
    }
    if (shape[1] % kTileRows != 0 || shape[2] % kSuperBlockK != 0) {
        throw ArtifactError(
            "iq-lane-tiles-v1 requires rows divisible by 16 and K divisible by 256");
    }
    IqLaneTilesGeometry out;
    out.experts     = shape[0];
    out.rows        = shape[1];
    out.columns     = shape[2];
    out.tiles       = out.rows / kTileRows;
    out.k_blocks    = out.columns / kSuperBlockK;
    out.chunk_bytes = kTileRows * block_bytes;
    out.table_bytes =
        format == NumericFormat::VQ4B6_BOOK32 || format == NumericFormat::VQ4B7_BOOK16 ? 4096 : 0;
    out.plane_bytes =
        checked_add(checked_mul(checked_mul(out.tiles, out.k_blocks, "IQ plane chunks"),
                                out.chunk_bytes, "IQ plane bytes"),
                    out.table_bytes, "IQ plane bytes");
    out.encoded_bytes = checked_mul(out.experts, out.plane_bytes, "IQ tensor encoded size");
    return out;
}

GgmlBlockRowsGeometry ggml_block_rows_geometry(NumericFormat format,
                                               std::span<const std::uint64_t> shape) {
    const auto block_bytes = ggml_block_bytes(format, StorageLayout::GgmlBlockRowsV1);
    if (shape.size() < 2 || shape.size() > 3) {
        throw ArtifactError("ggml-block-rows-v1 requires rank two or three");
    }
    std::uint64_t rows = 1;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] == 0) { throw ArtifactError("tensor shape dimensions must be positive"); }
        if (i + 1 < shape.size()) { rows = checked_mul(rows, shape[i], "GGML block rows"); }
    }
    GgmlBlockRowsGeometry out;
    out.rows    = rows;
    out.columns = shape.back();
    if (out.columns % kSuperBlockK != 0) {
        throw ArtifactError("ggml-block-rows-v1 requires K divisible by 256");
    }
    out.row_bytes     = out.columns / kSuperBlockK * block_bytes;
    out.encoded_bytes = checked_mul(out.rows, out.row_bytes, "GGML block tensor encoded size");
    return out;
}

} // namespace ninfer::artifact
