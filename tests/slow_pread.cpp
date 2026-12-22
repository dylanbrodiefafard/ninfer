// Preloaded into a server (LD_PRELOAD), stalls one of its disk reads: the first pread after the
// file $NINFER_STALL_FILE appears removes it and sleeps $NINFER_STALL_SECONDS before it reads. The
// disk keeps working for every other program.

#include <chrono>
#include <cstdlib>
#include <string>
#include <sys/syscall.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>

extern "C" ssize_t pread(int fd, void* buffer, std::size_t bytes, off_t offset) {
    static const char* const file    = std::getenv("NINFER_STALL_FILE");
    static const char* const seconds = std::getenv("NINFER_STALL_SECONDS");
    // Only one of the concurrent readers removes the file.
    if (file != nullptr && seconds != nullptr && ::unlink(file) == 0) {
        std::this_thread::sleep_for(std::chrono::seconds(std::stoi(seconds)));
    }
    return ::syscall(SYS_pread64, fd, buffer, bytes, offset);
}
