#pragma once

#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::test {

// Runs `body` with file descriptor 2 redirected to a temporary file and returns what it wrote;
// teardown diagnostics are read this way. stderr is unbuffered, so every fprintf in `body` reaches
// the file before the descriptor is restored. Throws std::runtime_error when the redirection fails
// and rethrows what `body` throws, with stderr restored.
template <typename Body>
std::string captured_stderr(Body&& body) {
    const auto check = [](bool ok, const char* what) {
        if (!ok) { throw std::runtime_error(what); }
    };
    const std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(std::tmpfile(), &std::fclose);
    check(file != nullptr, "cannot create a temporary file for stderr");
    std::fflush(stderr);
    const int saved = ::dup(STDERR_FILENO);
    check(saved >= 0, "cannot duplicate stderr");
    if (::dup2(::fileno(file.get()), STDERR_FILENO) < 0) {
        ::close(saved);
        throw std::runtime_error("cannot redirect stderr");
    }
    try {
        std::forward<Body>(body)();
    } catch (...) {
        ::dup2(saved, STDERR_FILENO);
        ::close(saved);
        throw;
    }
    std::fflush(stderr);
    const bool restored = ::dup2(saved, STDERR_FILENO) >= 0;
    ::close(saved);
    check(restored, "cannot restore stderr");
    // Nothing went through the FILE's buffer, so the descriptor holds every byte written.
    const int fd = ::fileno(file.get());
    check(::lseek(fd, 0, SEEK_SET) == 0, "cannot rewind the captured stderr");
    std::string text;
    std::array<char, 4096> buffer{};
    for (;;) {
        const ssize_t got = ::read(fd, buffer.data(), buffer.size());
        check(got >= 0, "cannot read the captured stderr");
        if (got == 0) { return text; }
        text.append(buffer.data(), static_cast<std::size_t>(got));
    }
}

} // namespace ninfer::test
