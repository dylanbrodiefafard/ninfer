#include "runtime/generation/record_log.h"

#include <cerrno>
#include <stdexcept>
#include <string>
#include <system_error>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ninfer::runtime::record_log {

void CloseFile::operator()(std::FILE* file) const noexcept {
    if (std::fclose(file) != 0) { std::cerr << "record log: close failed\n"; }
}

void append_line(std::FILE* file, std::string_view line) {
    if (std::fwrite(line.data(), 1, line.size(), file) != line.size() ||
        std::fputc('\n', file) == EOF) {
        throw std::system_error(errno, std::generic_category(), "write");
    }
}

void append_drops(std::FILE* file, std::uint64_t count) {
    append_line(file, R"({"count":)" + std::to_string(count) + R"(,"type":"drops"})");
}

void flush(std::FILE* file) {
    if (std::fflush(file) != 0) {
        throw std::system_error(errno, std::generic_category(), "flush");
    }
}

namespace {

// Opens and locks `path` as open() specifies and sets `bytes` to the file's size under the lock,
// after any earlier writer's close.
File open_locked(const std::filesystem::path& path, const std::string& context, off_t& bytes) {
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
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0 || ::fstat(fd, &status) != 0) {
        throw std::system_error(errno, std::generic_category(), context + "lock/stat");
    }
    // Another writer may have renamed the file between the open and the lock.
    struct stat named{};
    if (::stat(path.c_str(), &named) != 0 || named.st_ino != status.st_ino ||
        named.st_dev != status.st_dev) {
        throw std::runtime_error(context + "another process is replacing the file");
    }
    bytes = status.st_size;
    return file;
}

} // namespace

File open(const std::filesystem::path& path, int version, const char* name,
          std::uint64_t max_bytes) {
    const auto context = std::string(name) + " '" + path.string() + "': ";
    off_t bytes        = 0;
    File file          = open_locked(path, context, bytes);
    if (static_cast<std::uint64_t>(bytes) >= max_bytes) {
        std::filesystem::path older = path;
        older += ".1";
        std::filesystem::rename(path, older); // still locked, so no other writer is in it
        file = open_locked(path, context, bytes);
    }
    if (bytes > 0) {
        char last = '\0';
        if (::pread(::fileno(file.get()), &last, 1, bytes - 1) != 1) {
            throw std::runtime_error(context + "cannot read existing log tail");
        }
        // Keep even a crash-torn tail append-only, but don't concatenate it with the new session.
        if (last != '\n' && std::fputc('\n', file.get()) == EOF) {
            throw std::system_error(errno, std::generic_category(), context + "separate sessions");
        }
    }
    try {
        append_line(file.get(), R"({"type":"session","version":)" + std::to_string(version) + "}");
        flush(file.get());
    } catch (const std::exception& error) { throw std::runtime_error(context + error.what()); }
    return file;
}

} // namespace ninfer::runtime::record_log
