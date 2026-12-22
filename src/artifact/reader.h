#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace ninfer::artifact {

class ArtifactError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class NumericFormat {
    BF16,
    FP32,
    I32,
    Q4G64_F16S,
    Q5G64_F16S,
    Q6G64_F16S,
    W8G32_F16S,
    NVFP4,
    FP8_E4M3FN_ROW_BF16S,
    F3G32_E4M3FN,
    E2M1G16_E4M3FN,
    GGML_IQ1_M,
    GGML_IQ2_XXS,
    GGML_IQ2_XS,
    GGML_Q5_K,
    MXFP4_E2M1,
    MXB3_BOOK64,
    VQ4B6_BOOK32,
    VQ4B7_BOOK16,
};

enum class StorageLayout {
    ContiguousLeV1,
    RowSplitK128V1,
    BlockScaleK16M128x4V1,
    RowScaleV1,
    MoeExpertTilesV1,
    IqLaneTilesV1,
    GgmlBlockRowsV1,
};

enum class ResourceEncoding {
    RawBytesV1,
};

std::string_view format_name(NumericFormat format) noexcept;
std::string_view layout_name(StorageLayout layout) noexcept;
std::string_view encoding_name(ResourceEncoding encoding) noexcept;

std::uint64_t tensor_alignment(StorageLayout layout) noexcept;
std::uint64_t resource_alignment(ResourceEncoding encoding) noexcept;
std::uint64_t tensor_encoded_size(StorageLayout layout, NumericFormat format,
                                  std::span<const std::uint64_t> shape);

struct RowSplitGeometry {
    std::uint64_t rows                 = 0;
    std::uint64_t columns              = 0;
    std::uint64_t padded_columns       = 0;
    std::uint64_t group_size           = 0;
    std::uint64_t groups_per_row       = 0;
    std::uint64_t low_bytes_per_group  = 0;
    std::uint64_t high_bytes_per_group = 0;
    std::uint64_t low_plane_bytes      = 0;
    std::uint64_t high_plane_offset    = 0;
    std::uint64_t high_plane_bytes     = 0;
    std::uint64_t scale_plane_offset   = 0;
    std::uint64_t scale_plane_bytes    = 0;
    std::uint64_t encoded_bytes        = 0;
};

RowSplitGeometry row_split_geometry(NumericFormat format, std::span<const std::uint64_t> shape);

struct BlockScaleGeometry {
    std::uint64_t rows                  = 0;
    std::uint64_t columns               = 0;
    std::uint64_t groups_per_row        = 0;
    std::uint64_t k_tiles               = 0;
    std::uint64_t code_plane_bytes      = 0;
    std::uint64_t scale_plane_offset    = 0;
    std::uint64_t scale_plane_bytes     = 0;
    std::uint64_t weight_divisor_offset = 0;
    std::uint64_t encoded_bytes         = 0;
};

BlockScaleGeometry block_scale_geometry(NumericFormat format, std::span<const std::uint64_t> shape);

struct RowScaleGeometry {
    std::uint64_t rows               = 0;
    std::uint64_t columns            = 0;
    std::uint64_t code_plane_bytes   = 0;
    std::uint64_t scale_plane_offset = 0;
    std::uint64_t scale_plane_bytes  = 0;
    std::uint64_t encoded_bytes      = 0;
};

RowScaleGeometry row_scale_geometry(NumericFormat format, std::span<const std::uint64_t> shape);

// moe-expert-tiles-v1 over [experts, hidden, intermediate]: per expert, gate|up chunks of 16 gate
// and 16 up rows by 128 K, then down chunks of 32 rows by 128 K, padded to 256 bytes.
struct ExpertTilesGeometry {
    std::uint64_t experts        = 0;
    std::uint64_t hidden         = 0;
    std::uint64_t intermediate   = 0;
    std::uint64_t chunk_bytes    = 0;
    std::uint64_t gate_up_chunks = 0;
    std::uint64_t down_chunks    = 0;
    std::uint64_t record_bytes   = 0;
    std::uint64_t encoded_bytes  = 0;
};

ExpertTilesGeometry expert_tiles_geometry(NumericFormat format,
                                          std::span<const std::uint64_t> shape);

// iq-lane-tiles-v1 over [experts, rows, K] (GGML_IQ1_M, GGML_IQ2_XXS, GGML_IQ2_XS, MXFP4_E2M1,
// MXB3_BOOK64, VQ4B6_BOOK32, VQ4B7_BOOK16):
// per expert, a plane of chunks (16 rows by one 256-K segment), chunk (m, q) at (m * k_blocks + q)
// * chunk_bytes, each the bits of its 16 row segments (GGUF blocks, or MXFP4_E2M1's 136-byte
// segments) rearranged into lane streams; no padding. A VQ4B6_BOOK32 or VQ4B7_BOOK16
// plane ends with the table_bytes of its books.
struct IqLaneTilesGeometry {
    std::uint64_t experts       = 0;
    std::uint64_t rows          = 0;
    std::uint64_t columns       = 0;
    std::uint64_t tiles         = 0;
    std::uint64_t k_blocks      = 0;
    std::uint64_t chunk_bytes   = 0;
    std::uint64_t table_bytes   = 0;
    std::uint64_t plane_bytes   = 0;
    std::uint64_t encoded_bytes = 0;
};

IqLaneTilesGeometry iq_lane_tiles_geometry(NumericFormat format,
                                           std::span<const std::uint64_t> shape);

// ggml-block-rows-v1 over [rows, K] or [groups, rows, K] (GGML_Q5_K): the GGUF super-blocks of each
// row in K order, rows in C order, with no padding.
struct GgmlBlockRowsGeometry {
    std::uint64_t rows          = 0; // product of every dimension except K
    std::uint64_t columns       = 0;
    std::uint64_t row_bytes     = 0;
    std::uint64_t encoded_bytes = 0;
};

GgmlBlockRowsGeometry ggml_block_rows_geometry(NumericFormat format,
                                               std::span<const std::uint64_t> shape);

struct TensorDescriptor {
    std::string name;
    std::vector<std::uint64_t> shape;
    NumericFormat format;
    StorageLayout layout;
    std::uint64_t offset;
    std::uint64_t bytes;
};

struct ResourceDescriptor {
    std::string name;
    ResourceEncoding encoding;
    std::uint64_t offset;
    std::uint64_t bytes;
};

using ObjectDescriptor = std::variant<TensorDescriptor, ResourceDescriptor>;

std::string_view object_name(const ObjectDescriptor& object) noexcept;
std::uint64_t object_offset(const ObjectDescriptor& object) noexcept;
std::uint64_t object_bytes(const ObjectDescriptor& object) noexcept;

struct PayloadSpan {
    std::uint64_t absolute_offset;
    std::span<const std::byte> data;
};

struct ArtifactIdentity {
    std::string model_id;
    std::string weights_id;

    bool operator==(const ArtifactIdentity&) const = default;
};

struct TensorRowRange {
    std::uint64_t first_row;
    std::uint64_t rows;
};

// The name borrows from the Reader's inventory. An absent row range selects the whole tensor;
// row ranges select a rank-two matrix, including its corresponding codes, scales, and divisor.
struct TensorContentSelection {
    std::string_view name;
    std::optional<TensorRowRange> rows;
};

struct FileRange {
    std::uint64_t offset = 0;
    std::uint64_t bytes  = 0;
};

// One range of a parallel direct stream (Reader::stream). unit_bytes is the size of the
// range's logical records: every delivered chunk holds whole units, and the range holds a whole
// number of them.
struct StreamRange {
    FileRange range;
    std::size_t unit_bytes = 1;
};

// One delivered chunk: the ordinal of its StreamRange in the caller's list and its exact bytes,
// which lie in one read slot.
struct StreamChunk {
    std::size_t range = 0;
    PayloadSpan payload;
};

class Reader {
public:
    static constexpr std::size_t direct_io_alignment = 4096;
    // Production stream() geometry: six workers, each alternating between two 16 MiB slots. ZFS
    // splits every direct read into 128K record reads; six concurrent 16 MiB requests keep both
    // mirror children's sync-read queues full, which one sequential request cannot do between
    // two requests (plans/flash-next-startup-load.md, section 2).
    static constexpr std::size_t stream_slot_bytes = std::size_t{16} << 20;
    static constexpr std::size_t stream_slot_count = 12;
    // The calling thread's heartbeat period while stream() workers run.
    static constexpr std::chrono::milliseconds stream_heartbeat_period{100};
    using StreamSlots = std::span<const std::span<std::byte>>;
    using Completion  = std::function<void()>;
    using Consumer    = std::function<Completion(StreamChunk, std::size_t)>;
    using Heartbeat   = std::function<void()>;

    explicit Reader(const std::filesystem::path& path);
    ~Reader();

    Reader(Reader&&) noexcept;
    Reader& operator=(Reader&&) noexcept;
    Reader(const Reader&)            = delete;
    Reader& operator=(const Reader&) = delete;

    const ArtifactIdentity& identity() const noexcept;
    // SHA-256 of selected tensor descriptors and encoded bytes, canonicalized by name/range.
    // Selection belongs to the caller's numerical/state contract. File metadata, resources,
    // object placement, and unselected bytes are excluded. Partial NVFP4 rows must align to
    // 128-row scale tiles. Throws ArtifactError for invalid selections or digest failures.
    // Reads selected bytes; the artifact must remain immutable during use.
    [[nodiscard]] std::string
    tensor_content_identity(std::span<const TensorContentSelection> selections) const;
    // tensor_content_identity of every tensor, whole: the identity of all numerical content.
    [[nodiscard]] std::string all_tensors_content_identity() const;
    const std::vector<ObjectDescriptor>& objects() const noexcept;
    const ObjectDescriptor* find(std::string_view name) const noexcept;

    // The path this reader was opened with, for a consumer that streams the artifact again later.
    [[nodiscard]] std::filesystem::path path() const;
    std::uint64_t file_bytes() const noexcept;
    std::uint64_t payload_offset() const noexcept;
    PayloadSpan payload(const ObjectDescriptor& object) const;
    PayloadSpan payload(std::string_view name) const;
    std::size_t read_direct(std::uint64_t absolute_offset, std::span<std::byte> destination) const;
    // Direct I/O with exact unaligned edges for metadata, resources and hashing windows; no
    // page-cache reads. Returns the physical bytes read, including edge padding.
    [[nodiscard]] std::uint64_t read_bytes(std::uint64_t absolute_offset,
                                           std::span<std::byte> destination) const;
    /**
     * Reads every range with O_DIRECT on slots.size() / 2 worker threads and passes each chunk to
     * consume(chunk, slot) on the worker that read it. Chunks arrive in no particular order and
     * may be consumed concurrently; each holds whole units of its range, and every requested
     * byte is delivered exactly once (adjacent chunks may both read a shared edge block).
     *
     * A chunk is a pure function of its range and the slot size. In a range of unit 1, chunk
     * boundaries lie on absolute file offsets that are multiples of the slot size; otherwise a
     * chunk holds floor((slot - 4095) / unit) units, so its 4096-aligned request (the alignment
     * prefix plus the bytes) always fits one slot.
     *
     * Slots are caller-owned, disjoint, 4096-aligned spans of one equal size, a multiple of 4096
     * and at least 8192 bytes, and their count is even and nonzero; worker w owns slots 2w and
     * 2w + 1 and alternates between them (stream_slot_count slots of stream_slot_bytes in
     * production, pinned for device copies). A unit is at most the slot size less 4096.
     *
     * The consumer's optional completion must settle every access to the chunk's slot, also when
     * it throws; it runs on the same worker before the slot is read again and on every exit. A
     * throwing consumer must itself settle the accesses it returns no completion for. The first
     * failure stops further reads, every worker settles its pending completions and joins, and
     * the failure is rethrown. heartbeat, when set, runs on the calling thread about every
     * stream_heartbeat_period while workers run and once after they finish successfully; a
     * throwing heartbeat ends the stream like a failing worker. Slots and everything captured by
     * completions must outlive the call. Returns the physical bytes read, including edge
     * padding. Read, range, alignment and short-read failures throw ArtifactError.
     */
    [[nodiscard]] std::uint64_t stream(std::span<const StreamRange> ranges, StreamSlots slots,
                                       const Consumer& consume,
                                       const Heartbeat& heartbeat = {}) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::artifact
