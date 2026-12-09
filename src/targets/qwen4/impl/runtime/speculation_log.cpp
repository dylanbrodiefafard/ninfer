#include "targets/qwen4/impl/runtime/speculation_log.h"

#include <nlohmann/json.hpp>

#include <cerrno>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <system_error>
#include <type_traits>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {
namespace {

using nlohmann::json;

void append_line(std::FILE* file, const json& value) {
    const auto line = value.dump() + '\n';
    if (std::fwrite(line.data(), 1, line.size(), file) != line.size()) {
        throw std::system_error(errno, std::generic_category(), "write");
    }
}

void flush(std::FILE* file) {
    if (std::fflush(file) != 0) {
        throw std::system_error(errno, std::generic_category(), "flush");
    }
}

[[nodiscard]] const char* time_source_name(runtime::AdaptiveTimeSource source) noexcept {
    switch (source) {
    case runtime::AdaptiveTimeSource::Modelled:
        return "modelled";
    case runtime::AdaptiveTimeSource::Provisional:
        return "provisional";
    case runtime::AdaptiveTimeSource::Measured:
        return "measured";
    case runtime::AdaptiveTimeSource::Unknown:
        break;
    }
    return "unknown";
}

json encode(const SpeculationLogRecord& record) {
    return std::visit(
        [](const auto& row) -> json {
            if constexpr (std::is_same_v<std::decay_t<decltype(row)>, LoggedSpeculationRound>) {
                auto top1 = json::array();
                for (const float q : std::span(row.top1).first(row.draft_k)) { top1.push_back(q); }
                return {{"type", "round"},
                        {"id", row.request},
                        {"batch", row.batch},
                        {"c", row.concurrency},
                        {"helper", row.helper},
                        {"k", row.k},
                        {"draft_k", row.draft_k},
                        {"draft_extent", row.draft_extent},
                        {"extent", row.extent},
                        {"accepted", row.accepted},
                        {"published", row.published},
                        {"full_walk", row.full_walk},
                        {"prior_hazard_exposure", row.prior_hazard_exposure},
                        {"sampler", row.sampler},
                        {"top1", std::move(top1)}};
            } else if constexpr (std::is_same_v<std::decay_t<decltype(row)>, LoggedRoundTiming>) {
                json timing = {{"type", "timing"},
                               {"batch", row.batch},
                               {"c", row.concurrency},
                               {"k", row.k},
                               {"draft_k", row.draft_k},
                               {"helper", row.helper},
                               {"split", row.split},
                               {"valid", row.valid},
                               {"explored", row.explored},
                               {"time_source", time_source_name(row.time_source)},
                               {"replay_ms", row.replay_ms},
                               {"wall_ms", row.wall_ms},
                               {"tail_misses", row.tail_misses},
                               {"link_5090_mb", row.link_5090_mb}};
                if (row.helper) {
                    timing["helper_routes"] = row.helper_routes;
                    timing["link_r9700_mb"] = row.link_r9700_mb;
                    timing["wait_5090_ms"]  = row.wait_5090_ms;
                    timing["busy_r9700_ms"] = row.busy_r9700_ms;
                    timing["wait_r9700_ms"] = row.wait_r9700_ms;
                    timing["lead_r9700_ms"] = row.lead_r9700_ms;
                }
                return timing;
            } else {
                return {{"type", "request"},
                        {"id", row.request},
                        {"prompt_tokens", row.prompt_tokens},
                        {"output_tokens", row.output_tokens},
                        {"sampler", row.sampler},
                        {"temperature", row.temperature},
                        {"outcome", row.outcome}};
            }
        },
        record);
}

} // namespace

bool SpeculationLogQueue::try_push(std::span<const SpeculationLogRecord> batch) noexcept {
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
    const auto write = written_.load(std::memory_order_relaxed);
    if (batch.size() > capacity - (write - read_.load(std::memory_order_acquire))) { return false; }
    for (std::size_t i = 0; i < batch.size(); ++i) { records_[(write + i) % capacity] = batch[i]; }
    written_.store(write + batch.size(), std::memory_order_release);
    return true;
}

bool SpeculationLogQueue::try_pop(SpeculationLogRecord& record) noexcept {
    const auto read = read_.load(std::memory_order_relaxed);
    if (read == written_.load(std::memory_order_acquire)) { return false; }
    record = records_[read % capacity];
    read_.store(read + 1, std::memory_order_release);
    return true;
}

void SpeculationLog::CloseFile::operator()(std::FILE* file) const noexcept {
    if (std::fclose(file) != 0) { std::cerr << "speculation log: close failed\n"; }
}

SpeculationLog::File SpeculationLog::open(const std::filesystem::path& path) {
    const auto context = "speculation log '" + path.string() + "': ";
    // O_NOFOLLOW rejects a symlink as the final component. O_NONBLOCK keeps an existing FIFO
    // from blocking this open, so fstat rejects every non-regular file before any lock or write;
    // it has no effect on regular-file I/O.
    const int fd = ::open(path.c_str(),
                          O_RDWR | O_APPEND | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0600);
    if (fd < 0) { throw std::system_error(errno, std::generic_category(), context + "open"); }
    struct stat status{};
    const bool stat_ok    = ::fstat(fd, &status) == 0;
    const auto stat_error = errno;
    if (!stat_ok || !S_ISREG(status.st_mode)) {
        if (::close(fd) != 0) { std::cerr << context << "close failed\n"; }
        if (!stat_ok) {
            throw std::system_error(stat_error, std::generic_category(), context + "stat");
        }
        throw std::invalid_argument(context + "requires a regular file");
    }
    // fdopen takes ownership only on success. Its mode preserves the descriptor's O_APPEND.
    File file(::fdopen(fd, "a"));
    if (!file) {
        const auto error = errno;
        if (::close(fd) != 0) { std::cerr << context << "close failed\n"; }
        throw std::system_error(error, std::generic_category(), context + "fdopen");
    }
    // The tail check needs the size observed under the lock, after any earlier writer's close.
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0 || ::fstat(fd, &status) != 0) {
        throw std::system_error(errno, std::generic_category(), context + "lock/stat");
    }
    if (status.st_size > 0) {
        char last = '\0';
        if (::pread(fd, &last, 1, status.st_size - 1) != 1) {
            throw std::runtime_error(context + "cannot read existing log tail");
        }
        // Keep even a crash-torn tail append-only, but don't concatenate it with the new session.
        if (last != '\n' && std::fputc('\n', file.get()) == EOF) {
            throw std::system_error(errno, std::generic_category(), context + "separate sessions");
        }
    }
    try {
        append_line(file.get(), {{"type", "session"}, {"version", 1}});
        flush(file.get());
    } catch (const std::exception& error) { throw std::runtime_error(context + error.what()); }
    return file;
}

SpeculationLog::SpeculationLog(const std::filesystem::path& path)
    : file_(open(path)), writer_([this](const std::stop_token& stop) { run(stop); }) {}

SpeculationLog::~SpeculationLog() {
    writer_.request_stop();
    writer_.join();
    file_.reset();
    std::clog << "speculation log: dropped records=" << dropped() << '\n';
}

void SpeculationLog::submit(std::span<const SpeculationLogRecord> batch) noexcept {
    if (failed_.load(std::memory_order_relaxed) || !queue_.try_push(batch)) {
        dropped_.fetch_add(batch.size(), std::memory_order_relaxed);
    }
}

std::uint64_t SpeculationLog::dropped() const noexcept {
    return dropped_.load(std::memory_order_relaxed);
}

void SpeculationLog::run(const std::stop_token& stop) noexcept {
    try {
        std::uint64_t reported_drops = 0;
        for (;;) {
            const bool stopping = stop.stop_requested();
            SpeculationLogRecord record;
            std::size_t count = 0;
            while (count < SpeculationLogQueue::capacity && queue_.try_pop(record)) {
                append_line(file_.get(), encode(record));
                ++count;
            }
            const auto drops  = dropped();
            const bool report = drops != reported_drops || stopping;
            if (report) {
                append_line(file_.get(), {{"type", "drops"}, {"count", drops}});
                reported_drops = drops;
            }
            if (count != 0 || report) { flush(file_.get()); }
            // Once stopped, the producer has exited and at most one ringful remains.
            if (stopping) { break; }
            if (count < SpeculationLogQueue::capacity) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        }
    } catch (const std::exception& error) {
        failed_.store(true, std::memory_order_relaxed);
        std::cerr << "speculation log disabled after output error (pending records may be lost): "
                  << error.what() << '\n';
    }
}

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
