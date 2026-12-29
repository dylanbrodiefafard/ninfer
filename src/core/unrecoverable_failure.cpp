#include "core/unrecoverable_failure.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace ninfer {
namespace {

void write_and_abort(std::string_view message) noexcept {
    std::fprintf(stderr, "ninfer: unrecoverable failure: %.*s\n", static_cast<int>(message.size()),
                 message.data());
    std::abort();
}

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables): the process's one policy.
std::atomic<UnrecoverableFailureHandler> g_handler{&write_and_abort};
std::atomic_flag g_failing;
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

} // namespace

void set_unrecoverable_failure_handler(UnrecoverableFailureHandler handler) noexcept {
    g_handler.store(handler != nullptr ? handler : &write_and_abort, std::memory_order_release);
}

void unrecoverable_failure(std::string_view message) noexcept {
    if (g_failing.test_and_set(std::memory_order_acq_rel)) {
        // The first caller's handler is ending the process.
        for (;;) { std::this_thread::sleep_for(std::chrono::hours(1)); }
    }
    g_handler.load(std::memory_order_acquire)(message);
    std::abort();
}

} // namespace ninfer
