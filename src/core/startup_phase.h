#pragma once

#include <chrono>
#include <cstdio>
#include <exception>
#include <utility>

namespace ninfer {

// The steady-clock time of the process's static initialization, the origin of startup-phase
// end offsets.
inline const std::chrono::steady_clock::time_point startup_origin =
    std::chrono::steady_clock::now();

// Writes the startup-phase line (StartupPhase) of a phase that began at `start` and ends now.
inline void report_startup_phase(const char* name,
                                 std::chrono::steady_clock::time_point start) noexcept {
    const auto now                             = std::chrono::steady_clock::now();
    const std::chrono::duration<double> length = now - start;
    const std::chrono::duration<double> end    = now - startup_origin;
    std::fprintf(stderr, "startup-phase %s seconds=%.3f end=%.3f\n", name, length.count(),
                 end.count());
}

/**
 * Reports one startup phase as a single stderr line,
 * `startup-phase <name> seconds=<s> end=<s>`, when the object dies after the phase completed
 * normally: its wall time and the end's offset from startup_origin. A phase that unwinds reports
 * nothing: its error is the diagnostic. Phases may nest (an outer line includes its inner ones),
 * may run on different threads (a phase overlapped with another one ends after it started), and
 * report host wall time only: asynchronous GPU work a phase enqueued without waiting is charged
 * to whichever later phase synchronizes.
 */
class StartupPhase {
public:
    explicit StartupPhase(const char* name) noexcept
        : name_(name), unwinding_(std::uncaught_exceptions()),
          start_(std::chrono::steady_clock::now()) {}

    ~StartupPhase() {
        if (std::uncaught_exceptions() == unwinding_) { report_startup_phase(name_, start_); }
    }

    StartupPhase(const StartupPhase&)            = delete;
    StartupPhase& operator=(const StartupPhase&) = delete;
    StartupPhase(StartupPhase&&)                 = delete;
    StartupPhase& operator=(StartupPhase&&)      = delete;

private:
    const char* name_;
    int unwinding_;
    std::chrono::steady_clock::time_point start_;
};

// Runs `body` as the named startup phase and returns its result; a prvalue result is
// constructed in place, so this wraps a member initializer of a non-movable type.
template <class Body>
decltype(auto) timed_startup_phase(const char* name, Body&& body) {
    const StartupPhase phase(name);
    return std::forward<Body>(body)();
}

} // namespace ninfer
