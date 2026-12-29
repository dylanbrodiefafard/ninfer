#pragma once

// A bounded, append-only JSON-lines log of fixed-size records for diagnostics written from the
// Engine executor: the producer never allocates, locks or waits for I/O, and a batch that does not
// fit is dropped whole and counted. The speculation logs of the Qwen4 family and of the adaptive
// chain controller instantiate it with their own record variants and encoders.

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>

namespace ninfer::runtime {

namespace record_log {

struct CloseFile {
    void operator()(std::FILE* file) const noexcept;
};

using File = std::unique_ptr<std::FILE, CloseFile>;

// Opens `path` for one exclusive append session and writes the session header
// {"type":"session","version":version}. A file of `max_bytes` or more is first renamed to
// `path`.1, replacing that one. `name` begins the messages. Rejects a symlink as the final
// component and every non-regular file before any lock or write; a torn tail of an earlier session
// is separated by a newline. Throws std::system_error, std::invalid_argument or std::runtime_error
// with the path.
[[nodiscard]] File open(const std::filesystem::path& path, int version, const char* name,
                        std::uint64_t max_bytes);
// Appends one line; throws std::system_error on a short write.
void append_line(std::FILE* file, std::string_view line);
// Appends {"type":"drops","count":count}.
void append_drops(std::FILE* file, std::uint64_t count);
// Flushes; throws std::system_error on failure.
void flush(std::FILE* file);

} // namespace record_log

// SPSC ring: the Engine executor is the sole producer, the I/O thread the sole consumer. An entire
// batch fits or drops together.
template <class Record>
class RecordQueue {
public:
    static constexpr std::size_t capacity = 4096;

    [[nodiscard]] bool try_push(std::span<const Record> batch) noexcept {
        static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
        const auto write = written_.load(std::memory_order_relaxed);
        if (batch.size() > capacity - (write - read_.load(std::memory_order_acquire))) {
            return false;
        }
        for (std::size_t i = 0; i < batch.size(); ++i) {
            records_[(write + i) % capacity] = batch[i];
        }
        written_.store(write + batch.size(), std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool try_pop(Record& record) noexcept {
        const auto read = read_.load(std::memory_order_relaxed);
        if (read == written_.load(std::memory_order_acquire)) { return false; }
        record = records_[read % capacity];
        read_.store(read + 1, std::memory_order_release);
        return true;
    }

private:
    std::array<Record, capacity> records_{};
    alignas(64) std::atomic<std::uint64_t> written_{0};
    alignas(64) std::atomic<std::uint64_t> read_{0};
};

/**
 * Owns one exclusive append session on a regular file whose records are encoded as one JSON
 * line each by Encode. Construction performs I/O; submit is executor-thread-only and never waits
 * for I/O. The owner must stop the producer before destroying the log. Destruction joins the
 * writer after it drains the at most one ringful still queued, appends the final drops record,
 * flushes and closes; these writes cannot be interrupted, so a stalled filesystem stalls
 * destruction until its writes return. An output error disables the log, reports it once on
 * stderr and counts every later batch as dropped. Once the session has written max_bytes, full()
 * tells the producer to end it; later batches are still written.
 */
template <class Record, std::string (*Encode)(const Record&), int Version>
class RecordLog {
public:
    using Queue = RecordQueue<Record>;

    static constexpr std::uint64_t kUnlimited = std::numeric_limits<std::uint64_t>::max();

    // `name` begins the messages on stderr; a string literal.
    RecordLog(const std::filesystem::path& path, const char* name,
              std::uint64_t max_bytes = kUnlimited)
        : name_(name), max_bytes_(max_bytes),
          file_(record_log::open(path, Version, name, max_bytes)),
          writer_([this](const std::stop_token& stop) { run(stop); }) {}

    ~RecordLog() {
        writer_.request_stop();
        writer_.join();
        file_.reset();
        std::clog << name_ << ": dropped records=" << dropped() << '\n';
    }

    RecordLog(const RecordLog&)            = delete;
    RecordLog& operator=(const RecordLog&) = delete;

    void submit(std::span<const Record> batch) noexcept {
        if (failed_.load(std::memory_order_relaxed) || !queue_.try_push(batch)) {
            dropped_.fetch_add(batch.size(), std::memory_order_relaxed);
        }
    }

    [[nodiscard]] std::uint64_t dropped() const noexcept {
        return dropped_.load(std::memory_order_relaxed);
    }

    // Whether the session has written max_bytes.
    [[nodiscard]] bool full() const noexcept { return full_.load(std::memory_order_relaxed); }

private:
    void run(const std::stop_token& stop) noexcept {
        try {
            std::uint64_t reported_drops = 0;
            std::uint64_t written        = 0;
            for (;;) {
                const bool stopping = stop.stop_requested();
                Record record;
                std::size_t count = 0;
                while (count < Queue::capacity && queue_.try_pop(record)) {
                    const std::string line = Encode(record);
                    record_log::append_line(file_.get(), line);
                    written += line.size() + 1;
                    ++count;
                }
                if (written >= max_bytes_) { full_.store(true, std::memory_order_relaxed); }
                const auto drops  = dropped();
                const bool report = drops != reported_drops || stopping;
                if (report) {
                    record_log::append_drops(file_.get(), drops);
                    reported_drops = drops;
                }
                if (count != 0 || report) { record_log::flush(file_.get()); }
                // Once stopped, the producer has exited and at most one ringful remains.
                if (stopping) { break; }
                if (count < Queue::capacity) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
            }
        } catch (const std::exception& error) {
            failed_.store(true, std::memory_order_relaxed);
            std::cerr << name_ << " disabled after output error (pending records may be lost): "
                      << error.what() << '\n';
        }
    }

    const char* name_;
    std::uint64_t max_bytes_;
    record_log::File file_;
    Queue queue_;
    std::atomic<std::uint64_t> dropped_{0};
    std::atomic<bool> failed_{false};
    std::atomic<bool> full_{false};
    std::jthread writer_;
};

} // namespace ninfer::runtime
