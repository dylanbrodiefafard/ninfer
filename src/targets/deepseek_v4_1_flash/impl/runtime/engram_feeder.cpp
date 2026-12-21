#include "targets/deepseek_v4_1_flash/impl/runtime/engram_feeder.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

constexpr std::string_view kFormat      = "deepseek-v4.1-engram-iq4nl";
constexpr std::int64_t kRows            = 768'022'850;
constexpr std::int32_t kRowsPerPage     = 28;
constexpr std::int32_t kHotRowsPerPage  = 27;
constexpr std::int32_t kHotRecordOffset = 112;
constexpr std::int32_t kIoThreads       = 32;

std::int64_t header_integer(const nlohmann::json& value, const char* name) {
    if (!value.is_number_integer() ||
        (value.is_number_unsigned() &&
         value.get<std::uint64_t>() >
             static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))) {
        throw std::runtime_error(std::string("Engram tier: header ") + name +
                                 " must be an int64 integer");
    }
    return value.get<std::int64_t>();
}

struct TierHeader {
    PagedRowLayout layout;
    RankedRows hot;
    std::string content_identity;
};

TierHeader parse_header(const PagedRowFile& file, const std::string& binding,
                        Checkpoint checkpoint) {
    const std::array<std::uint8_t, kRowStorePageBytes> page = file.read_first_page();
    try {
        const auto* text = reinterpret_cast<const char*>(page.data());
        const auto json  = nlohmann::json::parse(text, text + ::strnlen(text, page.size()));
        const auto& hot  = json.at("hot");
        if (json.at("format") != kFormat || header_integer(json.at("version"), "version") != 1 ||
            json.at("row_codec") != "IQ4_NL" ||
            header_integer(json.at("row_bytes"), "row_bytes") != ops::kEngramRowBytes ||
            header_integer(json.at("rows"), "rows") != kRows ||
            header_integer(json.at("page_bytes"), "page_bytes") != kRowStorePageBytes ||
            header_integer(json.at("rows_per_page"), "rows_per_page") != kRowsPerPage ||
            header_integer(json.at("pages_offset"), "pages_offset") != kRowStorePageBytes ||
            header_integer(hot.at("rows_per_page"), "hot.rows_per_page") != kHotRowsPerPage ||
            header_integer(hot.at("row_offset"), "hot.row_offset") != kHotRecordOffset) {
            throw std::runtime_error("unsupported header layout");
        }
        if (json.at("artifact_binding") != binding) {
            throw std::runtime_error("artifact_binding " +
                                     json.at("artifact_binding").get<std::string>() +
                                     " does not match the artifact's " + binding);
        }
        const auto expected_digest = engram_source_sha256(checkpoint);
        const auto digest          = json.at("source").at("sha256").get<std::string>();
        if (digest != expected_digest) {
            throw std::runtime_error("source SHA-256 " + digest + " does not match checkpoint " +
                                     std::string(checkpoint_name(checkpoint)) + " (expected " +
                                     std::string(expected_digest) + ")");
        }
        TierHeader header{
            .layout = PagedRowLayout{.rows              = kRows,
                                     .record_bytes      = ops::kEngramRowBytes,
                                     .rows_per_page     = kRowsPerPage,
                                     .body_offset_bytes = kRowStorePageBytes},
            .hot    = RankedRows{.offset_bytes        = header_integer(hot.at("offset"), "hot.offset"),
                                 .entries             = header_integer(hot.at("rows"), "hot.rows"),
                                 .entries_per_page    = kHotRowsPerPage,
                                 .record_offset_bytes = kHotRecordOffset},
            // The members that determine every row's value; the hot-row ranking only places
            // rows in RAM.
            .content_identity = nlohmann::json{{"format", json.at("format")},
                                               {"version", json.at("version")},
                                               {"row_codec", json.at("row_codec")},
                                               {"artifact_binding", json.at("artifact_binding")},
                                               {"source", json.at("source")}}
                                    .dump(),
        };
        if (header_integer(json.at("pages"), "pages") != header.layout.body_pages()) {
            throw std::runtime_error("page count differs from the row count");
        }
        const std::int64_t hot_pages = header_integer(hot.at("pages"), "hot.pages");
        if (header.hot.entries < 0 || hot_pages < 0 ||
            header.hot.entries > hot_pages * kHotRowsPerPage) {
            throw std::runtime_error("hot-row section entries exceed its pages");
        }
        return header;
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(std::string("malformed header: ") + error.what());
    }
}

std::size_t staging_bytes(std::int32_t max_tokens) {
    if (max_tokens <= 0) {
        throw std::invalid_argument("Engram feeder: max_tokens must be positive");
    }
    return static_cast<std::size_t>(kEngramLayers) * static_cast<std::size_t>(max_tokens) *
           kEngramColumnBytes;
}

} // namespace

struct EngramFeeder::OpenedTier {
    PagedRowFile file;
    TierHeader header;

    OpenedTier(const std::filesystem::path& tier, const std::string& binding, Checkpoint checkpoint)
        : file(tier), header([&] {
              try {
                  return parse_header(file, binding, checkpoint);
              } catch (const std::runtime_error& error) {
                  throw std::runtime_error("Engram tier " + file.name() + ": " + error.what());
              }
          }()) {}
};

EngramFeeder::EngramFeeder(const std::filesystem::path& tier, const std::string& binding,
                           Checkpoint checkpoint, const EngramHash& hash,
                           std::uint64_t ram_capacity_bytes, std::int32_t max_tokens)
    : EngramFeeder(OpenedTier(tier, binding, checkpoint), hash, ram_capacity_bytes, max_tokens) {}

EngramFeeder::EngramFeeder(OpenedTier tier, const EngramHash& hash,
                           std::uint64_t ram_capacity_bytes, std::int32_t max_tokens)
    : hash_(hash), max_tokens_(max_tokens), staging_(staging_bytes(max_tokens)) {
    auto& header      = tier.header;
    content_identity_ = std::move(header.content_identity);
    store_ = std::make_unique<PagedRowStore>(std::move(tier.file),
                                             PagedRowStore::Options{.layout     = header.layout,
                                                                    .io_threads = kIoThreads,
                                                                    .measure_disk_batches = true});
    if (ram_capacity_bytes > 0 && header.hot.entries > 0) {
        resident_rows_ = std::min(store_->resident_slots(ram_capacity_bytes), header.hot.entries);
        if (!store_->load_resident_ranked(header.hot, resident_rows_)) {
            throw std::logic_error("Engram feeder: the resident load stopped without a request");
        }
    }
    rows_.resize(static_cast<std::size_t>(kEngramLayers) * kEngramColumns *
                 static_cast<std::size_t>(max_tokens));
    gathers_.reserve(static_cast<std::size_t>(max_tokens));
    for (std::int32_t t = 1; t <= max_tokens; ++t) {
        gathers_.push_back(Gather{this, static_cast<std::size_t>(t) * kEngramColumns});
    }
}

void EngramFeeder::prepare(std::span<const Segment> segments, std::int32_t tokens) {
    if (tokens < 1 || tokens > max_tokens_) {
        throw std::invalid_argument("Engram feeder: 1 to max_tokens columns per gather");
    }
    const auto per_module = static_cast<std::size_t>(tokens) * kEngramColumns;
    const std::span<std::int64_t> rows(rows_.data(), kEngramLayers * per_module);
    std::size_t first = 0;
    for (const Segment& segment : segments) {
        if (segment.tokens.size() > (per_module - first) / kEngramColumns) {
            throw std::invalid_argument("Engram feeder: segments exceed the declared columns");
        }
        const std::size_t count = segment.tokens.size() * kEngramColumns;
        hash_.rows(segment.history, segment.tokens,
                   {rows.subspan(first, count), rows.subspan(per_module + first, count)});
        first += count;
    }
    if (first != per_module) {
        throw std::invalid_argument("Engram feeder: segments do not fill the declared columns");
    }
    rows_per_module_ = per_module;
    failure_         = nullptr;
}

std::span<const std::uint8_t> EngramFeeder::gather_now() {
    const std::size_t count = kEngramLayers * rows_per_module_;
    const std::span<std::uint8_t> out(static_cast<std::uint8_t*>(staging_.data()),
                                      count * ops::kEngramRowBytes);
    store_->gather(std::span<const std::int64_t>(rows_).first(count), out, RowReplay::Immediate);
    return out;
}

EngramFeeder::Ready
EngramFeeder::enqueue(const std::array<Tensor, kEngramLayerIds.size()>& device_rows,
                      std::int32_t tokens, cudaStream_t compute) {
    auto* const transfer = transfer_.get();
    auto& gather         = gathers_.at(static_cast<std::size_t>(tokens) - 1);
    const auto bytes     = gather.rows_per_module * ops::kEngramRowBytes;
    CUDA_CHECK(cudaEventRecord(forked_.get(), compute));
    CUDA_CHECK(cudaStreamWaitEvent(transfer, forked_.get(), 0));
    constexpr std::array callbacks{&gather_module<0>, &gather_module<1>};
    Ready events{};
    for (std::size_t i = 0; i < callbacks.size(); ++i) {
        CUDA_CHECK(cudaLaunchHostFunc(transfer, callbacks[i], &gather));
        CUDA_CHECK(cudaMemcpyAsync(device_rows[i].data,
                                   static_cast<const std::uint8_t*>(staging_.data()) + i * bytes,
                                   bytes, cudaMemcpyHostToDevice, transfer));
        events[i] = ready_[i].get();
        CUDA_CHECK(cudaEventRecord(events[i], transfer));
    }
    return events;
}

template <std::size_t Module>
void CUDART_CB EngramFeeder::gather_module(void* payload) noexcept {
    const auto& gather      = *static_cast<const Gather*>(payload);
    auto& feeder            = *gather.feeder;
    const std::size_t count = gather.rows_per_module;
    const std::size_t bytes = count * ops::kEngramRowBytes;
    const std::span<std::uint8_t> out(
        static_cast<std::uint8_t*>(feeder.staging_.data()) + Module * bytes, bytes);
    if (!feeder.failure_) {
        try {
            if (feeder.rows_per_module_ != count) {
                throw std::logic_error(
                    "Engram feeder: prepared column count differs from the forward");
            }
            const auto started = std::chrono::steady_clock::now();
            feeder.store_->gather(
                std::span<const std::int64_t>(feeder.rows_).subspan(Module * count, count), out,
                RowReplay::Immediate);
            const auto elapsed = std::chrono::steady_clock::now() - started;
            if constexpr (Module == 0) {
                feeder.gather_elapsed_ = elapsed;
            } else {
                feeder.gather_elapsed_ += elapsed;
            }
            return;
        } catch (...) { feeder.failure_ = std::current_exception(); }
    }
    // A host node cannot abort the graph. Zero scales let the helper round drain, but the
    // forward may update device state from zero inputs. The owner rethrows before publication;
    // the failure is Engine-fatal, not a recoverable round error.
    std::ranges::fill(out, std::uint8_t{0});
}

EngramStats EngramFeeder::metrics() const noexcept {
    return {.resident_rows     = store_->resident_row_accesses(),
            .cached_rows       = store_->cached_row_accesses(),
            .disk_rows         = store_->disk_row_accesses(),
            .disk_read_bytes   = store_->pages_read() * kRowStorePageBytes,
            .disk_read_batch   = store_->disk_read_batches(),
            .round_gather      = decode_gathers_.snapshot(),
            .round_helper_join = std::nullopt};
}

void EngramFeeder::check_failure() const {
    if (failure_) { std::rethrow_exception(failure_); }
}

void EngramFeeder::drain(cudaStream_t compute) noexcept {
    // Preserve the original exception while making sure neither stream still borrows the round.
    static_cast<void>(cudaStreamSynchronize(compute));
    static_cast<void>(cudaStreamSynchronize(transfer_.get()));
}

} // namespace ninfer::targets::deepseek_v4_1_flash
