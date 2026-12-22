// LD_PRELOAD library of deepseek_helper_check.py's `ahead`: holds the process's first read of each
// Engram layer's rows for SLOW_READ_SECONDS, as a stalled disk would.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { PAGE_BYTES = 4096, ROWS_PER_PAGE = 28 };

// The table's rows end here; its list of frequent rows follows, which the server loads at startup.
static const off_t body_end = (off_t)(27429388 + 1) * PAGE_BYTES;
// Rows below this one belong to layer 1, the others to layer 14 (text/engram head offsets).
static const off_t second_layer_row = 384006168;

ssize_t pread(int fd, void* buffer, size_t bytes, off_t offset) {
    static ssize_t (*_Atomic real)(int, void*, size_t, off_t);
    static atomic_flag held[2] = {ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT};
    if (!real) { real = (ssize_t (*)(int, void*, size_t, off_t))dlsym(RTLD_NEXT, "pread"); }
    struct stat status;
    // No other file that the server opens is as large as the table.
    if (offset >= PAGE_BYTES && offset < body_end && fstat(fd, &status) == 0 &&
        status.st_size >= body_end) {
        const int layer = offset / PAGE_BYTES - 1 >= second_layer_row / ROWS_PER_PAGE;
        if (!atomic_flag_test_and_set(&held[layer])) {
            const char* seconds  = getenv("SLOW_READ_SECONDS");
            struct timespec left = {.tv_sec = seconds ? atoi(seconds) : 0};
            while (nanosleep(&left, &left) != 0) {}
            fprintf(stderr, "held the first row read of Engram module %d for %s s\n", layer,
                    seconds);
        }
    }
    return real(fd, buffer, bytes, offset);
}
