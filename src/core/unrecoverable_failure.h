#pragma once

// The end of a process that can neither continue nor unwind.

#include <string_view>

namespace ninfer {

/**
 * Called once, on the thread that found the failure, with a message that names the cause. It must
 * end the process and never return. Other threads still run and may be blocked for good in a
 * device runtime, so the handler must not join threads, run destructors or exit handlers
 * (std::exit) or wait for device work; std::_Exit after writing its own record is the expected
 * end.
 */
using UnrecoverableFailureHandler = void (*)(std::string_view message) noexcept;

// Installs the process's handler; null restores the default, which writes the message to stderr
// and aborts. The application owns this policy and sets it before it starts device work. Any
// thread.
void set_unrecoverable_failure_handler(UnrecoverableFailureHandler handler) noexcept;

/**
 * Ends the process through the installed handler. For a failure that leaves a thread blocked in a
 * device runtime call that will not return, or device objects that cannot be released: no
 * exception can reach the blocked thread, and unwinding would block in the same runtime. Only the
 * first call runs the handler; a call from another thread meanwhile waits for the process to end.
 * Aborts if the handler returns. Any thread.
 */
[[noreturn]] void unrecoverable_failure(std::string_view message) noexcept;

} // namespace ninfer
